# For Zir

`site/` is the whole website: plain files, nothing to build. Every push to `main` publishes it on
GitHub Pages (see `.github/workflows/pages.yml`).
It plays by itself from start to end: the butterfly writes "i made it for you Zir", the lilies
bloom with kind words for her, the willow and swing with words for the two of you, the note for
Zir, the ring, the note for us, then "i love you 3000" and the days counter.

- All the words: `site/story.js`
- The song: `site/media/song.m4a` (browsers only allow sound after her first touch, so the
  first touch anywhere starts it; the little record in the corner pauses it)
- To check it quickly: open the site with `?fast=6` at the end of the address

Re-render a picture after changing its Python file (needs numpy, pygame, ffmpeg):

    python render_web.py lilies phone out      # or desktop; or willow / ring
    cp out/*.mp4 out/*.jpg site/media/

Credits: the scenes in lily_bouquet.py, willow_swing.py and diamond_ring.py are signed halilcolak.dev.
Lettering is Fleur De Leah and the letters are set in TeX Gyre Pagella (both open fonts).
