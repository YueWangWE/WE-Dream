# WE-Dream

Research website for **WE-Dream: Generalizable Humanoid World-Action Models with Latent-Action Pretraining and Routed Attention**.

The website source belongs on the [`website` branch of YueWangWE/WE-Dream](https://github.com/YueWangWE/WE-Dream/tree/website). The code repository's `main` branch is separate. The official project URL is [https://yuewangwe.github.io/WE-Dream/](https://yuewangwe.github.io/WE-Dream/). Its GitHub Pages project path is `/WE-Dream/`.

## Source and production files

Edit `index.html`, `app.js`, `styles.css`, `modules/`, and `data/`. The production page loads content-hashed JavaScript and CSS entry points, with section and playback code split into on-demand chunks. Source edits to JavaScript or CSS do not reach that page until the bundles are rebuilt. JSON metadata and existing media remain separate static files with document-relative URLs.

With Node.js 18+ and npm installed, run from the repository root:

```sh
node scripts/build-site.mjs
node scripts/build-site.mjs --check
```

The script uses pinned esbuild 0.25.12 through npm's tool cache. Its first run needs access to the npm registry; no project dependency installation or persistent `node_modules` directory is needed. It bundles the opening application separately from the Method, Data, Results, and vendored HLS modules. Those modules load only when a section approaches the viewport or playback is requested. The CSS entry order matches the source preview, and font URLs retain their relative `assets/fonts/` paths.

A build writes `app.bundle.<sha256-prefix>.js`, `styles.bundle.<sha256-prefix>.css`, and hashed modules in `chunks/`, then updates their two URL attributes and the managed search/share metadata in `index.html`. It preserves the embedded hero atlas and visible page content, and leaves media untouched. It does not delete the bundles it replaces; remove superseded bundles and chunks before committing, so the branch holds one current build. Rebuild after each completed editing pass, refresh the homepage-derived sharing cover, and check the generated metadata. Deployment is a separate operation.

`--check` compiles into a temporary directory and exits nonzero if the production bundles, their entry URLs, page metadata, or sharing-cover source fingerprint are stale. It does not modify website files. This verifies packaging, not the availability of every video or browser playback. Add any new standalone stylesheet to `styleSources` in the build script and to the local source preview's stylesheet list, in the same cascade order.

## Preview and deployment

The local `Start-preview.command` workflow, when present, serves the source modules directly. Its media proxy can supply files omitted from a sparse checkout using the [original project website](https://liangheng121.github.io/WE-Dream-web/). That proxy and the local preview files are development tools, not part of the production site. A working preview therefore does not prove that a sparse folder is ready to upload.

Deployment requires a **complete checkout of the `website` branch**, including the tracked MP4 files, HLS playlists and segments, posters, fonts, and figures. For a fresh complete checkout:

```sh
git clone --branch website --single-branch https://github.com/YueWangWE/WE-Dream.git WE-Dream-site
cd WE-Dream-site
node scripts/build-site.mjs --check
```

If deliberately preparing an existing sparse checkout for deployment, `git sparse-checkout disable` materializes the omitted tracked files and can download substantial media. Do this only when a full deployment checkout is needed. Do not publish the current sparse working folder by copying its visible files. Production has no fallback to the original website; all referenced assets must be served from the new site's own checkout.

When publication is authorized, build a deployment artifact from the `website` branch and publish it through GitHub Pages. The branch holds the current bundles and the assets the page references, so it can be published as it is. Keep `.nojekyll`. Review the bundled page through a static server at a project subpath such as `/WE-Dream/`, and verify Data videos, ID/L1/L2 navigation and playback, fonts, Method, and Results there. Do not use the source-preview middleware for this production check, because it replaces the bundles with source modules and may conceal missing media. The build command itself never commits, pushes, changes Pages settings, or publishes.

## Site size

GitHub Pages supports published sites up to 1 GB. The `website` branch holds the files the page references, together with the source modules, build scripts and license notices: about 981 MB in total. The two 1080p copies of each demonstration, the `stream1080` HLS rendition and the `hd1080` MP4 fallback, account for about 708 MB of that.

Check the total before adding media. Replace a file rather than keeping the earlier variant beside it, and remove media that no playlist or data file references. Earlier versions remain available in the Git history. License and source notices stay with the directories they cover, including where the media they describe has been replaced.

## Opening-wall media loading

The opening wall uses 40 complete 320 × 180, 15 fps previews totaling 5.66 MB; original 1080p demonstrations remain available on selection. The preview files preserve complete action timing. Lower-page manifests and section code are requested near their sections instead of competing with the initial wall. The opening wall does not prefetch every HD startup fragment. HD prefix warming begins on hover, keyboard focus or selection; full-resolution playback and fallback remain unchanged. This removes 40 speculative requests (5.87 MB for the current wall). A first visit to an unprepared demonstration still needs its HD startup bytes; the lightweight preview remains available during the transition.

## Section video delivery

Data mosaics and Method illustrations use full-duration inline renditions sized for their small windows. The files preserve the original frame rate and action timeline; original sources remain in the checkout, and Data fullscreen switches to the original rendition. Visible mosaic tiles receive a short playback buffer before the next tile starts. One automatic retry handles a transient native-video failure, followed by an explicit retry control if it still fails.

ID, L1, L2, and long-horizon demonstrations have aligned 480p and original 1080p HLS renditions. Playback starts at 480p, builds a small buffer, then adapts to measured bandwidth and player size. Immutable playlists and initialization bytes travel with the gallery metadata; video fragments still use normal HTTP byte ranges. The original MP4 remains the fallback. Lower-page media is requested near the relevant section, independently of the static opening text.

EgoWE grid videos start at 320 × 180 and can adapt to 480 × 270; fullscreen uses the original video. Learned-skill excerpts start at 480 × 270 and can adapt to 1920 × 1080 when enlarged. These players keep short buffers and stop loading when inactive. Method uses compact native MP4 files with WebP posters.

When packaging the site, omit obsolete generated variants from the published artifact while retaining them in the source checkout. Keep current entry points, their chunks, all referenced media, fallback sources, and licenses. Check the assembled artifact against the hosting size limit before publication.

## Search and sharing previews

The build reads the visible title, TL;DR, linked contributors, resource links, and the project video element from `index.html`, then writes the title, description, keywords, robots, canonical, Open Graph, and X card tags and the structured data (website, page, code repository, project video) into the initial HTML. It also writes `sitemap.xml`, which lists the page with its sharing image and project video. `data/site.json` holds the official page URL, the sharing-image settings, the keyword list, and the project video's publication date and length in seconds; update the last two when the video is replaced. Search descriptions and structured credit text also reflect the roles marked next to the visible names. This describes the project page, not a scholarly citation; use the manuscript's formal author order when adding a citation later. `node scripts/page-metadata.mjs --check` checks metadata without rebuilding bundles.

The sitemap is served at `https://yuewangwe.github.io/WE-Dream/sitemap.xml`. A `robots.txt` in this branch would have no effect, because crawlers read it only from the root of the host; submit the sitemap address to search engines directly.

The sharing image is a browser render of the current opening screen, using the same title, typography, names, and actual demonstration posters. Refresh it after each completed editing pass:

1. Build the page, then run `node scripts/prepare-share-cover.mjs`.
2. Serve the checkout locally and open `.local-preview/share-cover.html`. Capture a **1600 × 840** viewport after fonts load. The export freezes the real poster wall and excludes playback; it does not introduce generated robot imagery.
3. Inspect the full image and a small card preview. Save the image under `assets/social/` with a new filename, update `data/site.json` with the correct dimensions, extension, and `sourceFingerprint` from `.local-preview/share-cover-source.json`, then rebuild and run `--check`.

The export and its source fingerprint are local review files; do not publish `.local-preview/`. Rendering happens only when preparing an updated cover, not on each page visit. A new image filename helps distinguish releases, but platforms control their own preview caches. Test the final public URL on the target platforms after deployment; a local render does not confirm their crawler output.

## Results

The results explorer includes policy comparisons, pretraining objectives, data scaling, and routing with inference latency. Routing performance and latency are separate comparisons: the robot evaluation uses RTC for action-only inference; the latency benchmark holds other settings constant.

Third-party licenses and media source attribution are retained with their assets.
