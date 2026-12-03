// Reads the posts currently rendered on an x.com timeline. No X API; only what the page shows.
// Returns an array shaped like kestrel's PostIn. Run it in the page (evaluate), scroll, run again;
// X virtualises the timeline, so collect after each scroll and let kestrel de-duplicate by id.
() => {
  const num = (label, word) => {
    // aria-label of the action bar: "12 replies, 4 reposts, 210 likes, 9 bookmarks, 15234 views"
    const m = label.match(new RegExp("([\\d,.]+[KMB]?)\\s+" + word, "i"));
    return m ? m[1] : null;
  };
  const out = [];
  for (const art of document.querySelectorAll('article[data-testid="tweet"]')) {
    const texts = art.querySelectorAll('[data-testid="tweetText"]');
    const main = texts[0];
    if (!main) continue;

    // The post's own permalink is the <a> wrapping its first <time>.
    const time = art.querySelector("time[datetime]");
    const link = time ? time.closest("a[href*='/status/']") : null;
    const href = link ? link.getAttribute("href") : null;
    const m = href ? href.match(/^\/([A-Za-z0-9_]{1,15})\/status\/(\d+)/) : null;

    const userBox = art.querySelector('[data-testid="User-Name"]');
    let author = m ? m[1] : null;
    let authorName = null;
    if (userBox) {
      const handle = [...userBox.querySelectorAll("span")].map((s) => s.textContent).find((t) => t && t.startsWith("@"));
      if (handle && !author) author = handle.slice(1);
      const first = userBox.querySelector("span");
      authorName = first ? first.textContent : null;
    }
    if (!author) continue;

    // A quoted post renders its own tweetText inside a nested link block.
    let quoted = null;
    if (texts.length > 1) quoted = texts[1].innerText;

    const group = art.querySelector('[role="group"][aria-label]');
    const label = group ? group.getAttribute("aria-label") : "";
    const ctx = art.querySelector('[data-testid="socialContext"]');
    const plain = art.innerText || "";

    out.push({
      id: m ? m[2] : null,
      url: m ? "https://x.com" + href.split("?")[0].replace(/\/(analytics|photo\/\d+|video\/\d+)$/, "") : null,
      author,
      author_name: authorName,
      text: main.innerText,
      created_at: time ? time.getAttribute("datetime") : null,
      replies: num(label, "repl"),
      reposts: num(label, "repost"),
      likes: num(label, "like"),
      bookmarks: num(label, "bookmark"),
      views: num(label, "view"),
      quoted_text: quoted,
      is_reply: /(^|\n)Replying to\s/.test(plain),
      has_media: !!art.querySelector('[data-testid="tweetPhoto"], video'),
      promoted: /(^|\n)(Ad|Promoted)(\n|$)/.test(plain) || !!art.querySelector('[data-testid="placementTracking"]'),
      social_context: ctx ? ctx.innerText : null,
    });
  }
  return out;
}
