const header = document.querySelector('#site-header');
const links = [...document.querySelectorAll('#site-header nav a, #mobile-nav a')];
const sections = [...document.querySelectorAll('#site-header nav a')]
  .map(link => ({ hash: link.hash, element: document.querySelector(link.hash) }))
  .filter(section => section.element);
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


(()=>{function align(){const c=document.querySelector('.hero-content'),h=document.querySelector('.hero'),t=document.querySelector('.hero-tldr');if(!c||!h||!t)return;c.style.setProperty('--hero-shift','0px');if(innerWidth<=760)return;const distance=h.getBoundingClientRect().bottom-t.getBoundingClientRect().bottom-36;c.style.setProperty('--hero-shift',Math.max(0,distance)*(2/3)+'px')}document.fonts.ready.then(align);window.addEventListener('resize',align)})();
