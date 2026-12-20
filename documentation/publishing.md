# GitHub Pages

The static project page is `docs/index.html`; all assets are relative to `docs/`, so the page supports the `/Recoverability-KD/` project URL without a build step.

In repository **Settings → Pages**, select **Deploy from a branch → main → /docs → Save**. The resulting URL is `https://loosiu.github.io/Recoverability-KD/`. `docs/.nojekyll` bypasses Jekyll processing.

Preview locally with `python -m http.server 8080 --directory docs`, then open `http://localhost:8080`. The scientific source code and the page share one repository; no second user-site repository is required.
