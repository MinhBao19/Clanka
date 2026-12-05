"""Render detections on the frame that generated the published observation."""

import cv2

from clanka_perception.annotation import draw_observation


def draw_preview(image, scene):
    image = draw_observation(image, scene)
    ok, jpeg = cv2.imencode(".jpg", image)
    return jpeg.tobytes() if ok else None


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baxter workspace camera</title>
<style>
body { margin: 0; background: #12161d; color: #eef2f6; font: 16px system-ui; }
main { max-width: 960px; margin: 24px auto; padding: 0 16px; }
header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 8px; margin-bottom: 12px; }
h1 { font-size: 20px; margin: 0; }
#status { color: #b9c8d5; font-size: 14px; }
img { display: block; width: 100%; height: auto; border-radius: 8px; background: #1c2530; }
</style>
<main>
  <header><h1>Baxter workspace camera</h1><span id="status">Connecting to perception</span></header>
  <img width="640" height="400" alt="Live workspace camera with object detections">
</main>
<script>
const preview = document.querySelector('img');
const status = document.querySelector('#status');
let current;
async function update() {
  try {
    const response = await fetch('/preview.jpg', {cache: 'no-store', signal: AbortSignal.timeout(1000)});
    if (!response.ok) throw new Error('Preview unavailable');
    const next = URL.createObjectURL(await response.blob());
    preview.src = next;
    if (current) URL.revokeObjectURL(current);
    current = next;
    status.textContent = 'Live detection';
  } catch {
    status.textContent = 'Waiting for a fresh camera frame';
    if (current) URL.revokeObjectURL(current);
    current = undefined;
    preview.removeAttribute('src');
  }
  setTimeout(update, 125);
}
update();
</script>
</html>
"""
