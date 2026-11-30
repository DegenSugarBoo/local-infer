Build an original browser game in this folder: index.html plus game.js (plain JavaScript, HTML5 canvas, no libraries, no external assets).

Gameplay: a small round creature flies through a side-scrolling cave. Gravity pulls it down; pressing Space, clicking or tapping gives it an upward flap. Pairs of stalactite/stalagmite columns scroll in from the right with a vertical gap at a random height; touching a column, the ceiling or the floor ends the run.

Requirements:
1. Start screen ("Press Space to start"), playing state and game-over screen with the score and "Press Space to restart".
2. Score +1 for each column pair passed; show it at the top. Keep a best score in localStorage.
3. Frame-rate-independent movement (use the requestAnimationFrame timestamp delta).
4. Difficulty rises slowly: columns get a bit faster every 5 points.
5. Simple drawn graphics with canvas shapes: gradient background, the creature with an eye, columns.
6. When done, check game.js with `node --check game.js`, then briefly list what you built.

You may use web_search (and web_fetch) for inspiration and technique first, e.g. canvas game loops, delta-time physics, circle-rectangle collision, or nice-looking canvas visual effects. Keep the game original: do not copy any existing game's name, art or code.
