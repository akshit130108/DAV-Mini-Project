# Deploying (output only, no code)

Upload **index.html** — it is fully self-contained (charts are embedded), no other files needed.

- **Netlify:** drag-and-drop the `deploy` folder at app.netlify.com/drop
- **GitHub Pages:** put `index.html` in a repo → Settings → Pages → deploy from branch
- **Vercel:** `vercel deploy` inside this folder
- **Any host / college server:** just open or upload `index.html`

Do NOT deploy `notebooks/*.ipynb` or `source_with_code/` — those contain the code.
