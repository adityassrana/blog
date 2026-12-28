document.addEventListener("DOMContentLoaded", () => {
  const content = document.querySelector(".post-content");
  if (!content) return;

  const headings = Array.from(content.querySelectorAll("h2[id], h3[id]"));
  if (headings.length < 2) return;

  const aside = document.createElement("aside");
  aside.id = "scrollspy-toc";
  aside.setAttribute("aria-label", "Table of Contents");

  const title = document.createElement("div");
  title.className = "toc-title";
  title.textContent = "On this page";
  aside.appendChild(title);

  const list = document.createElement("ul");
  const linksByHeadingId = new Map();
  headings.forEach((heading) => {
    const item = document.createElement("li");
    item.className = `toc-${heading.tagName.toLowerCase()}`;

    const link = document.createElement("a");
    link.href = `#${heading.id}`;
    link.textContent = heading.textContent.replace(/#\s*$/, "").trim();

    item.appendChild(link);
    list.appendChild(item);
    linksByHeadingId.set(heading.id, link);
  });

  aside.appendChild(list);
  document.body.appendChild(aside);

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;

        linksByHeadingId.forEach((link) => link.classList.remove("active"));
        linksByHeadingId.get(entry.target.id)?.classList.add("active");
      });
    },
    { rootMargin: "0px 0px -75% 0px", threshold: 0.1 }
  );

  headings.forEach((heading) => observer.observe(heading));
});
