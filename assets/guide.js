export default function ({parentElement: root, data}) {
  const byId = id => root.querySelector(`#${id}`);
  const cat = byId("cat");
  const guide = byId("guide");
  const menu = byId("menu");
  const answer = byId("answer");
  const options = byId("options");
  const image = cat.querySelector("img");
  const size = byId("size");

  image.hidden = !data.image;
  image.onerror = () => { image.hidden = true; };
  if (data.image) image.src = data.image;

  function compact(value) {
    cat.classList.toggle("small", value);
    size.textContent = value ? "请猫猫回来" : "缩成小问号";
  }
  // Only the display preference persists. Never store search or document data.
  try { compact(sessionStorage.getItem("lf-guide-small") === "1"); }
  catch { compact(false); }
  size.onclick = () => {
    const small = !cat.classList.contains("small");
    compact(small);
    try { sessionStorage.setItem("lf-guide-small", small ? "1" : "0"); }
    catch { /* Storage can be disabled inside an embedded app. */ }
    guide.hidePopover();
    cat.focus({preventScroll: true});
  };

  // Use the visible section on long pages, without tracking scroll or reading form fields.
  function currentSection() {
    let section = data.sections.start;
    let nearest = -Infinity;
    for (const [id, item] of Object.entries(data.sections)) {
      if (id === "start") continue;
      const heading = document.getElementById(id);
      if (!heading?.getClientRects().length) continue;
      const top = heading.getBoundingClientRect().top;
      if (top <= window.innerHeight * 0.65 && top > nearest) {
        nearest = top;
        section = item;
      }
    }
    return section;
  }

  function showMenu() {
    const section = currentSection();
    byId("topic").textContent = section.label;
    byId("intro").textContent = section.intro;
    menu.hidden = false;
    answer.hidden = true;
    options.replaceChildren();
    for (const [question, explanation] of section.questions) {
      const button = document.createElement("button");
      button.textContent = question;
      button.onclick = () => {
        menu.hidden = true;
        answer.hidden = false;
        guide.querySelector(".paper").scrollTop = 0;
        byId("question").textContent = question;
        byId("explanation").textContent = explanation;
        byId("question").focus({preventScroll: true});
        byId("back").onclick = () => {
          menu.hidden = false;
          answer.hidden = true;
          button.focus();
        };
      };
      options.append(button);
    }
  }

  // Native popover handles click-away, Esc and keyboard focus restoration.
  guide.onbeforetoggle = event => {
    if (event.newState === "open") showMenu();
  };
  guide.ontoggle = event => {
    if (event.newState === "open") guide.querySelector(".paper").scrollTop = 0;
  };
}
