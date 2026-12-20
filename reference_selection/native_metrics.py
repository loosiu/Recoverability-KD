"""Native-pixel reciprocal checks for dense MINIMA maps (no homography gate)."""
import torch
from torch.nn import functional as F

POLICY = dict(confidence=0.2, cycle_px=3.0, min_support_fraction=0.15,
              min_tile_fraction=0.25, min_pixels=64, tile_grid=8,
              min_pixels_per_tile=4, scope='provisional geometric candidate selection; not calibrated accuracy')


def identity_grid(height, width, device):
    yy, xx = torch.meshgrid(torch.arange(height, device=device),
                            torch.arange(width, device=device), indexing='ij')
    return torch.stack(((xx+.5)*2/width-1, (yy+.5)*2/height-1), -1).float()[None]


def inside(grid, height, width):
    bounds = grid.new_tensor([1-1/width, 1-1/height])
    return torch.isfinite(grid).all(-1) & (grid.abs() <= bounds+1e-6).all(-1)


@torch.no_grad()
def direction_metrics(forward, reverse, confidence, reverse_confidence, policy=None):
    policy = POLICY if policy is None else policy
    b, h, w, _ = forward.shape
    assert b == 1 and reverse.shape == forward.shape
    assert confidence.shape == reverse_confidence.shape == (1, h, w)
    valid = inside(forward, h, w) & torch.isfinite(confidence)
    reverse_valid = inside(reverse, h, w) & torch.isfinite(reverse_confidence)
    safe_forward = torch.where(valid[..., None], forward, forward.new_full((), 2.0))
    safe_reverse = torch.where(reverse_valid[..., None], reverse, torch.zeros_like(reverse))
    returned = F.grid_sample(safe_reverse.permute(0, 3, 1, 2), safe_forward,
                             mode='bilinear', padding_mode='zeros', align_corners=False).permute(0, 2, 3, 1)
    stencil = F.grid_sample(reverse_valid[:, None].float(), safe_forward,
                            mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0]
    sampled_conf = F.grid_sample(torch.nan_to_num(reverse_confidence)[:, None], safe_forward,
                                mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0]
    eligible = (valid & (stencil >= 1-1e-4) & inside(returned, h, w)
                & (confidence >= policy['confidence']) & (sampled_conf >= policy['confidence']))
    error = ((returned-identity_grid(h, w, forward.device))*forward.new_tensor([w/2, h/2])).norm(dim=-1)
    support = eligible & torch.isfinite(error) & (error <= policy['cycle_px'])
    pixels = int(support.sum())
    fraction = pixels/(h*w)
    grid = policy['tile_grid']
    tiles = sum(int(support[:, gy*h//grid:(gy+1)*h//grid, gx*w//grid:(gx+1)*w//grid].sum())
                >= policy['min_pixels_per_tile'] for gy in range(grid) for gx in range(grid))
    tile_fraction = tiles/(grid*grid)
    failures = []
    if pixels < policy['min_pixels']:
        failures.append('insufficient_supported_pixels')
    if fraction < policy['min_support_fraction']:
        failures.append('insufficient_native_area_support')
    if tile_fraction < policy['min_tile_fraction']:
        failures.append('insufficient_spatial_distribution')
    values = error[eligible]
    result = dict(passed=not failures, failures=failures, supported_pixels=pixels,
                  support_fraction=fraction, tile_fraction=tile_fraction,
                  confident_pixels=int(eligible.sum()),
                  cycle_median_px=float(values.median()) if values.numel() else None,
                  support_cycle_median_px=float(error[support].median()) if pixels else None,
                  min_confidence_median=float(torch.minimum(confidence, sampled_conf)[support].median()) if pixels else None)
    result.update(support_mask=support, min_confidence=torch.minimum(confidence, sampled_conf),
                  cycle_error=error, forward_grid=forward)
    return result


def serial_metrics(result):
    return {key: value for key, value in result.items() if not isinstance(value, torch.Tensor)}


def object_support(result, boxes):
    mask = result['support_mask'][0]
    h, w = mask.shape
    reports = []
    for box in boxes:
        x, y, bw, bh = box['bbox']
        # Coordinates are Thermal GT only, never applied to the RGB map.
        x0, x1 = max(0, int(x)), min(w, int(x+bw+0.9999))
        y0, y1 = max(0, int(y)), min(h, int(y+bh+0.9999))
        pixels = int(mask[y0:y1, x0:x1].sum()) if x1>x0 and y1>y0 else 0
        area = max(1, (x1-x0)*(y1-y0))
        reports.append(dict(annotation_id=box['id'], bbox=box['bbox'], supported_pixels=pixels,
                            support_fraction=pixels/area, has_two_points=pixels>=2))
    return dict(boxes=len(reports), boxes_with_two_points=sum(r['has_two_points'] for r in reports),
                supported_pixels=sum(r['supported_pixels'] for r in reports), per_box=reports,
                scope='support inside Thermal GT; not independently verified same-object correspondence')
