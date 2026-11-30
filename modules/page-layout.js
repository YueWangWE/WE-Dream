const header = document.querySelector('#site-header');
const links = [...document.querySelectorAll('#site-header nav a, #mobile-nav a')];
const sections = [...document.querySelectorAll('#site-header nav a')]
  .map(link => ({ hash: link.hash, element: document.querySelector(link.hash) }))
  .filter(section => section.element);
const chapterRail = header.querySelector('nav');
for (const link of chapterRail.querySelectorAll('a')) {
  const label = document.createElement('span');
  label.className = 'chapter-label';
  label.textContent = link.textContent;
  link.replaceChildren(label);
}
let scheduled = false;
let current = null;
let requested = null;
function updateCurrentSection() {
  scheduled = false;
  const marker = Math.max(header.getBoundingClientRect().bottom + 12, Math.min(innerHeight * .22, 180));
  let active = '';
  for (const section of sections) {
    if (section.element.getBoundingClientRect().top <= marker) active = section.hash;
  }
  if (scrollY > 0 && scrollY + innerHeight >= document.documentElement.scrollHeight - 4) active = requested || sections.at(-1)?.hash || active;
  header.classList.toggle('is-scrolled', scrollY > 40);
  const showChapters = document.querySelector('.hero').getBoundingClientRect().bottom <= innerHeight * .45;
  header.classList.toggle('has-chapter-nav', showChapters);
  chapterRail.inert = innerWidth > 760 && !showChapters;
  if (current === active) return;
  current = active;
  for (const link of links) {
    if (link.hash === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
function scheduleUpdate() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(updateCurrentSection);
}
// At the bottom, two short sections can fit together. Preserve an explicit
// navigation choice until the reader resumes scrolling.
for (const link of links) link.addEventListener('click', () => { requested = link.hash; scheduleUpdate(); });
function resumeScrollTracking() { requested = null; scheduleUpdate(); }
window.addEventListener('wheel', resumeScrollTracking, { passive: true });
window.addEventListener('touchstart', resumeScrollTracking, { passive: true });
window.addEventListener('keydown', event => {
  if (['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', ' '].includes(event.key)) resumeScrollTracking();
});
window.addEventListener('pointerdown', event => { if (event.target === document.documentElement) resumeScrollTracking(); });
window.addEventListener('scroll', scheduleUpdate, { passive: true });
window.addEventListener('resize', scheduleUpdate);
window.addEventListener('hashchange', scheduleUpdate);
window.addEventListener('pageshow', scheduleUpdate);
new ResizeObserver(scheduleUpdate).observe(document.querySelector('main'));
document.fonts.ready.then(scheduleUpdate);
updateCurrentSection();




// Keep the project movie entirely out of the opening-page media requests.
const overviewVideo = document.querySelector('.overview-video');
const overviewPlay = document.querySelector('.overview-video-play');
if (overviewVideo && overviewPlay) {
  function revealOverviewPoster() {
    if (!overviewVideo.getAttribute('poster')) overviewVideo.poster = overviewVideo.dataset.poster;
  }
  if ('IntersectionObserver' in window) {
    const posterObserver = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      revealOverviewPoster();
      posterObserver.disconnect();
    }, { rootMargin: '300px 0px' });
    posterObserver.observe(overviewVideo);
  }
  overviewPlay.addEventListener('click', async () => {
    if (overviewPlay.disabled) return;
    overviewPlay.disabled = true;
    revealOverviewPoster();
    if (!overviewVideo.getAttribute('src')) overviewVideo.src = overviewVideo.dataset.src;
    overviewVideo.controls = true;
    overviewPlay.hidden = true;
    try {
      await overviewVideo.play();
      overviewVideo.focus({ preventScroll: true });
    } catch {
      overviewPlay.hidden = false;
      overviewPlay.focus({ preventScroll: true });
    } finally {
      overviewPlay.disabled = false;
    }
  });
  overviewVideo.addEventListener('error', () => {
    overviewPlay.hidden = false;
    overviewPlay.disabled = false;
  });
}
