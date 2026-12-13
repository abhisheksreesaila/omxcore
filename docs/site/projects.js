// Shared by the project covers. Keep the project navigation on one line.
document.addEventListener('DOMContentLoaded', () => {
  const projects = [
    ['omxplorer', 'Robot recordings', '/', '#56d47b'],
    ['omxconsole', 'Local AI studio', '/omxcode/omxconsole.html', '#ffb269'],
    ['omxome', 'Personal assistant', '/omxcode/omxome.html', '#e7ac84'],
    ['omxcore', 'Data engine', '/omxcore/', '#67bcff'],
    ['omxpert', 'Expert placement', 'https://abhisheksreesaila.github.io/omxpert/', '#ffcd55'],
    ['omxcode', 'App framework', '/omxcode/', '#ff7480'],
    ['omxqua', 'Design system', '/omxqua/', '#c084fc']
  ];
  const name = document.body.dataset.project;
  const brand = document.querySelector('.project-brand, .lnav .brand, .top .brand, .brand-isl');
  if (brand) {
    const picker = document.createElement('details');
    picker.className = 'project-switch';
    const current = projects.find(p => p[0] === name);
    picker.style.setProperty('--project-color', current[3]);
    picker.innerHTML = `<summary aria-label="Explore omxlabs projects, current project ${name}">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true">
        <path d="M8 3h8M10 3v7L4 20q0 1 1 1h14q1 0 1-1l-6-10V3M7 15h10"/>
      </svg>${name}<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m3 5 4 4 4-4"/></svg>
    </summary>
    <div class="project-list"><strong>omxlabs</strong>${projects.map(([label, role, path, color]) =>
      `<a href="${new URL(path, 'https://omxlabs.tech')}" style="--project-color:${color}" ${name === label ? 'aria-current="page"' : ''}>${label}<small>${role}</small></a>`
    ).join('')}<a href="https://omxlabs.tech/omxcode/gallery/">App gallery ↗</a></div>`;
    brand.replaceWith(picker);
    document.addEventListener('click', e => { if (!picker.contains(e.target)) picker.open = false; });
    document.addEventListener('keydown', e => {
      if (picker.open && e.key === 'Escape') {
        picker.open = false;
        picker.querySelector('summary').focus();
      }
    });
    picker.addEventListener('focusout', e => {
      if (e.relatedTarget && !picker.contains(e.relatedTarget)) picker.open = false;
    });
  }
  // Expose content behind deep links, including visits through browser history.
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    const fold = target.closest('details.project-fold:not([open])');
    if (fold) {
      fold.open = true;
      target.scrollIntoView();
    }
  }
  addEventListener('hashchange', reveal);
  reveal();
});
