// Resource panels are independent of the video wall's asynchronous loading.
export function mountHeroResources(root) {
  if (!root) return;
  const triggers = [...root.querySelectorAll('.hero-resource-picker > button')];
  const panels = new Map(triggers.map(trigger => [trigger, root.querySelector(`#${trigger.getAttribute('aria-controls')}`)]));
  let active = null;

  function close({ restoreFocus = false } = {}) {
    const previous = active;
    for (const [trigger, panel] of panels) {
      panel.hidden = true;
      trigger.setAttribute('aria-expanded', 'false');
    }
    active = null;
    if (restoreFocus) previous?.focus({ preventScroll: true });
  }

  for (const [trigger, panel] of panels) {
    trigger.addEventListener('click', () => {
      const opening = active !== trigger;
      close();
      if (opening) {
        active = trigger;
        panel.hidden = false;
        trigger.setAttribute('aria-expanded', 'true');
      }
    });
  }
  root.addEventListener('keydown', event => {
    if (event.key === 'Escape' && active) {
      event.preventDefault();
      event.stopPropagation();
      close({ restoreFocus: true });
    }
  });
  root.addEventListener('click', event => {
    if (!event.target.closest('.hero-resource-picker')) close();
  });
  document.addEventListener('pointerdown', event => {
    if (!root.contains(event.target)) close();
  });
  document.addEventListener('focusin', event => {
    if (!root.contains(event.target)) close();
  });
}
