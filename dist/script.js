(() => {
  const links = [...document.querySelectorAll('.section-nav a')];
  const sections = links.map(link => document.querySelector(link.hash)).filter(Boolean);
  function updateNavigation() {
    const marker = window.innerHeight / 4;
    const atBottom = Math.ceil(window.scrollY + window.innerHeight) >= document.documentElement.scrollHeight;
    const current = atBottom ? sections.at(-1) : sections.find(section => {
      const { top, bottom } = section.getBoundingClientRect();
      return top <= marker && bottom > marker;
    });
    links.forEach(link => link.classList.toggle('current', link.hash === `#${current?.id}`));
  }
  window.addEventListener('scroll', updateNavigation, { passive: true });
  window.addEventListener('resize', updateNavigation);
  window.addEventListener('load', updateNavigation);
  updateNavigation();
})();

(() => {
  const table = document.querySelector('#leaderboard .scores');
  if (!table) return;

  const body = table.tBodies[0];
  const rows = [...body.rows];
  const metrics = [...table.tHead.rows[0].cells].slice(2);
  for (const header of metrics) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = header.textContent;
    header.replaceChildren(button);
    button.addEventListener('click', () => {
      const ascending = header.getAttribute('aria-sort') === 'descending';
      const score = row => Number(row.cells[header.cellIndex].textContent);
      const sorted = [...rows].sort((a, b) => (ascending ? 1 : -1) * (score(a) - score(b)));
      body.append(...sorted);
      table.querySelector('th[aria-sort]').removeAttribute('aria-sort');
      header.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    });
  }
})();
