const $ = (id) => document.getElementById(id);
const videos = [$('original'), $('cropped')];
const select = $('clip'), play = $('play'), timeline = $('timeline'), status = $('status');
let clips = [], current = 0, wantsPlay = false, starting = false, changing = false, scrubbing = false, generation = 0;
const stamp = (n) => `${Math.floor((n || 0) / 60)}:${String(Math.floor((n || 0) % 60)).padStart(2, '0')}`;
const pauseBoth = () => videos.forEach((v) => v.pause());
function update() {
  const duration = Number.isFinite(videos[0].duration) ? videos[0].duration : 0;
  if (duration) timeline.max = String(duration);
  if (!scrubbing) timeline.value = String(videos[0].currentTime || 0);
  $('time').textContent = `${stamp(videos[0].currentTime)} / ${stamp(duration)}`;
  play.textContent = wantsPlay ? '暂停' : '播放';
  play.setAttribute('aria-pressed', String(wantsPlay));
}
async function resume() {
  if (!wantsPlay || starting || changing || scrubbing || videos.some((v) => v.seeking || v.readyState < 3)) return;
  const version = generation;
  if (Math.abs(videos[0].currentTime - videos[1].currentTime) > .08) {
    videos[1].currentTime = videos[0].currentTime;
    return;
  }
  starting = true;
  try {
    await Promise.all(videos.map((v) => v.play()));
    if (version === generation && wantsPlay) status.textContent = '同步播放';
  } catch (error) {
    if (version !== generation) return;
    if (error.name !== 'AbortError') {
      wantsPlay = false; pauseBoth(); status.textContent = '点击“播放”开始对比。';
    }
  } finally {
    if (version === generation) {
      starting = false; update();
      if (wantsPlay && videos.every((v) => v.readyState >= 3) && videos.some((v) => v.paused)) requestAnimationFrame(resume);
    }
  }
}
function metadata(video, signal) {
  return new Promise((resolve, reject) => {
    function finish(error) {
      video.removeEventListener('loadeddata', loaded);
      video.removeEventListener('error', failed);
      signal.removeEventListener('abort', aborted);
      if (error) reject(error); else resolve();
    }
    const loaded = () => finish();
    const failed = () => finish(new Error('video'));
    const aborted = () => finish(new DOMException('Superseded', 'AbortError'));
    video.addEventListener('loadeddata', loaded, {once:true});
    video.addEventListener('error', failed, {once:true});
    signal.addEventListener('abort', aborted, {once:true});
    if (video.readyState >= 2) finish();
  });
}
let loadController;
async function choose(index) {
  loadController?.abort(); loadController = new AbortController();
  const version = ++generation;
  current = (index + clips.length) % clips.length;
  const clip = clips[current];
  changing = true; starting = false; wantsPlay = true; scrubbing = false; pauseBoth();
  select.value = clip.id; $('count').textContent = `${current + 1} / ${clips.length}`;
  timeline.disabled = true; play.disabled = true; $('restart').disabled = true;
  status.textContent = '正在加载两种画面…'; timeline.value = '0'; $('time').textContent = `0:00 / ${stamp(clip.duration)}`;
  videos[1].style.objectPosition = `50% ${clip.objectPositionY}%`;
  videos.forEach((v, i) => {
    v.poster = i ? clip.croppedPoster : clip.poster;
    v.src = i ? clip.croppedSrc : clip.src; v.load();
  });
  try {
    await Promise.all(videos.map((v) => metadata(v, loadController.signal)));
    if (version !== generation) return;
    changing = false; timeline.disabled = false; play.disabled = false; $('restart').disabled = false;
    update(); await resume();
  } catch (error) {
    if (version !== generation || error.name === 'AbortError') return;
    changing = false; wantsPlay = false; pauseBoth();
    status.textContent = '视频未能加载，请换一个片段或刷新重试。'; update();
  }
}
play.addEventListener('click', () => {
  wantsPlay = !wantsPlay;
  if (wantsPlay) resume(); else { pauseBoth(); status.textContent = '已暂停'; }
  update();
});
$('restart').addEventListener('click', () => {
  pauseBoth(); wantsPlay = true; videos.forEach((v) => { v.currentTime = 0; }); update(); resume();
});
timeline.addEventListener('input', () => {
  scrubbing = true; pauseBoth();
  const t = Number(timeline.value); videos.forEach((v) => { v.currentTime = t; });
  $('time').textContent = `${stamp(t)} / ${stamp(videos[0].duration)}`;
});
timeline.addEventListener('change', () => { scrubbing = false; update(); resume(); });
select.addEventListener('change', () => choose(clips.findIndex((c) => c.id === select.value)));
$('previous').addEventListener('click', () => choose(current - 1));
$('next').addEventListener('click', () => choose(current + 1));
videos.forEach((v) => {
  v.addEventListener('error', () => {
    if (!changing) { wantsPlay = false; pauseBoth(); status.textContent = '视频加载中断，请重新选择片段或刷新重试。'; update(); }
  });
  v.addEventListener('canplay', resume);
  v.addEventListener('seeked', () => { update(); resume(); });
  v.addEventListener('waiting', () => {
    if (wantsPlay && !changing && !scrubbing) { pauseBoth(); status.textContent = '正在缓冲，准备同步继续…'; }
  });
});
videos[0].addEventListener('timeupdate', () => {
  update();
  if (wantsPlay && !changing && !scrubbing && !videos[1].seeking && Math.abs(videos[0].currentTime - videos[1].currentTime) > .08) {
    videos[1].currentTime = videos[0].currentTime;
  }
});
document.querySelectorAll('.fullscreen').forEach((button) => button.addEventListener('click', async () => {
  try { if (document.fullscreenElement) await document.exitFullscreen(); else await button.parentElement.requestFullscreen(); }
  catch { status.textContent = '当前浏览器不支持全屏，请使用浏览器缩放查看。'; }
}));
try {
  const response = await fetch('data/egowe-comparison.json?v=20261108a');
  if (!response.ok) throw new Error('manifest');
  clips = (await response.json()).clips;
  select.replaceChildren(...clips.map((c) => new Option(c.label, c.id)));
  select.disabled = false; $('previous').disabled = false; $('next').disabled = false;
  await choose(0);
} catch {
  status.textContent = '无法加载对比素材，请刷新重试。';
}
