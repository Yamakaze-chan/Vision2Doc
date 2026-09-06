#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
facebook_page_crawler.py

Thu thập bài viết public từ Facebook Page bằng Playwright (trình duyệt thật),
phù hợp khi bạn KHÔNG quản lý Page và muốn giảm thao tác kéo/nhập thủ công.

Lưu ý:
- Script chỉ đọc nội dung được trình duyệt của bạn nhìn thấy.
- Không vượt CAPTCHA/checkpoint, không gọi GraphQL nội bộ của Facebook.
- DOM Facebook thay đổi thường xuyên, nên selector có thể cần cập nhật.
- Với khoảng ngày rất cũ (ví dụ 2019-2021), Facebook không có cơ chế "jump to date"
  ổn định cho public Page; script vẫn phải cuộn từ bài mới về bài cũ.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

import dateparser
from playwright.sync_api import Locator, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright


OUTPUT_COLUMNS = [
    "STT",
    "post_id",
    "brand",
    "category",
    "platform",
    "post_url",
    "post_date",
    "content_type",
    "caption_text",
    "word_count",
    "weekend",
    "external_link",
    "shares",
    "likes_reactions",
    "comments_count",
    "views_count",
    "follower_count",
    "image_file_or_link",
    "days_since_published",
    "beauty_words_pct",
    "agency_words_pct",
    "experience_words_pct",
    "ai_text_prob",
    "beauty_objects_pct",
    "agency_visual_pct",
    "experience_visual_pct",
    "ai_image_prob",
    "brand_reputation_index",
    "collected_by",
    "collection_date",
    "notes",
    "target_date_window",
]


@dataclass
class Target:
    brand: str
    category: str
    page_url: str
    target_date_window: str
    collected_by: str = ""
    notes: str = ""


def normalize_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def word_count(text: str) -> int:
    # Tách từ unicode tương đối tốt cho tiếng Việt/Anh.
    return len(re.findall(r"\b[\wÀ-ỹ'’-]+\b", text or "", flags=re.UNICODE))


def parse_human_count(value: str | None) -> Optional[int]:
    """
    Hỗ trợ:
      940
      1,234
      1.2K
      1,2K
      2.4M
      3,1 Tr
      12 N (một số giao diện Việt hóa dùng N = nghìn)
    """
    if not value:
        return None

    s = normalize_ws(value).lower()
    s = s.replace("\u00a0", " ")

    m = re.search(r"(\d[\d.,\s]*)(?:\s*)(k|m|b|n|tr|triệu|nghìn|thousand|million|billion)?", s)
    if not m:
        return None

    num_raw = m.group(1).strip().replace(" ", "")
    suffix = (m.group(2) or "").lower()

    # 1,234 -> 1234; 1,2K -> 1.2K; 1.234K thường có thể là 1.234K.
    if suffix:
        num_raw = num_raw.replace(",", ".")
        # Nếu có nhiều dấu chấm, giữ dấu cuối như decimal hiếm gặp,
        # còn lại xem như phân cách hàng nghìn.
        if num_raw.count(".") > 1:
            parts = num_raw.split(".")
            num_raw = "".join(parts[:-1]) + "." + parts[-1]
    else:
        num_raw = num_raw.replace(",", "").replace(".", "")

    try:
        num = float(num_raw)
    except ValueError:
        return None

    factor = 1
    if suffix in {"k", "n", "nghìn", "thousand"}:
        factor = 1_000
    elif suffix in {"m", "tr", "triệu", "million"}:
        factor = 1_000_000
    elif suffix in {"b", "billion"}:
        factor = 1_000_000_000

    return int(round(num * factor))


def parse_target_window(text: str) -> tuple[Optional[date], Optional[date]]:
    """
    Ví dụ:
      2019-2021 (human-baseline)
      2019-2021
      2026-02-01..2026-06-30
      2026-02-01 to 2026-06-30
      2026-02-01 - 2026-06-30
      2026
    """
    text = (text or "").strip()
    if not text:
        return None, None

    m = re.search(r"\b(20\d{2})\s*[-–—]\s*(20\d{2})\b", text)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        return date(y1, 1, 1), date(y2, 12, 31)

    dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if len(dates) >= 2:
        return date.fromisoformat(dates[0]), date.fromisoformat(dates[1])
    if len(dates) == 1:
        d = date.fromisoformat(dates[0])
        return d, d

    m = re.search(r"\b(20\d{2})\b", text)
    if m:
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)

    return None, None


def parse_fb_date(text: str | None, relative_base: Optional[datetime] = None) -> Optional[date]:
    if not text:
        return None

    s = normalize_ws(text)

    # Loại bớt các từ thừa hay gặp trong aria-label.
    s = re.sub(
        r"\b(Facebook|Public|Shared with Public|Đã chia sẻ với Công khai|Công khai)\b",
        " ",
        s,
        flags=re.I,
    )
    s = normalize_ws(s)

    dt = dateparser.parse(
        s,
        settings={
            "RELATIVE_BASE": relative_base or datetime.now(),
            "PREFER_DATES_FROM": "past",
            "RETURN_AS_TIMEZONE_AWARE": False,
        },
        languages=None,  # auto detect, hỗ trợ EN/VI
    )
    return dt.date() if dt else None


def canonicalize_facebook_url(url: str) -> str:
    if not url:
        return ""
    url = url.split("#")[0]
    if url.startswith("/"):
        url = "https://www.facebook.com" + url
    return url


def unwrap_facebook_redirect(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.netloc.endswith("l.facebook.com") and parsed.path.startswith("/l.php"):
        q = parse_qs(parsed.query)
        if q.get("u"):
            return unquote(q["u"][0])
    return url


def is_external_url(url: str) -> bool:
    if not url.startswith(("http://", "https://")):
        return False
    host = urlparse(url).netloc.lower().split(":")[0]
    blocked = (
        "facebook.com",
        "fb.com",
        "fb.watch",
        "messenger.com",
        "instagram.com",
    )
    return not any(host == b or host.endswith("." + b) for b in blocked)


def extract_post_id(post_url: str) -> str:
    if not post_url:
        return ""

    parsed = urlparse(post_url)
    qs = parse_qs(parsed.query)

    for key in ("story_fbid", "fbid"):
        if qs.get(key):
            return qs[key][0]

    patterns = [
        r"/posts/([^/?#]+)",
        r"/videos/([^/?#]+)",
        r"/reel/([^/?#]+)",
        r"/permalink/([^/?#]+)",
    ]
    for p in patterns:
        m = re.search(p, parsed.path)
        if m:
            return m.group(1)

    # Fallback cho permalink kiểu /photo/?fbid=...
    return ""


def looks_like_post_url(url: str) -> bool:
    if not url:
        return False
    u = url.lower()
    return any(
        token in u
        for token in (
            "/posts/",
            "/videos/",
            "/reel/",
            "/permalink/",
            "story_fbid=",
            "fbid=",
        )
    )


def safe_inner_text(locator: Locator, timeout: int = 1500) -> str:
    try:
        return locator.inner_text(timeout=timeout)
    except Exception:
        return ""


def safe_attr(locator: Locator, name: str) -> str:
    try:
        return locator.get_attribute(name, timeout=1200) or ""
    except Exception:
        return ""


def find_page_follower_count(page: Page) -> Optional[int]:
    try:
        body = page.locator("body").inner_text(timeout=3000)
    except Exception:
        return None

    patterns = [
        r"([\d.,]+\s*(?:K|M|B|N|Tr)?)\s+followers\b",
        r"([\d.,]+\s*(?:K|M|B|N|Tr)?)\s+người theo dõi\b",
        r"([\d.,]+\s*(?:K|M|B|N|Tr)?)\s+followers?[\s·]",
    ]
    for p in patterns:
        m = re.search(p, body, flags=re.I)
        if m:
            return parse_human_count(m.group(1))
    return None


def find_metric(text: str, labels: list[str]) -> Optional[int]:
    if not text:
        return None

    # Chấp nhận label sau số: "1.2K comments", "214 shares"
    suffix = "|".join(re.escape(x) for x in labels)
    m = re.search(
        rf"([\d.,]+\s*(?:K|M|B|N|Tr)?)\s*(?:{suffix})\b",
        text,
        flags=re.I,
    )
    if m:
        return parse_human_count(m.group(1))

    # Chấp nhận label trước số: "Comments 610"
    m = re.search(
        rf"(?:{suffix})\s*([\d.,]+\s*(?:K|M|B|N|Tr)?)",
        text,
        flags=re.I,
    )
    if m:
        return parse_human_count(m.group(1))
    return None


def first_large_image(article: Locator) -> str:
    try:
        result = article.locator("img").evaluate_all(
            """
            imgs => imgs
              .map(img => ({
                src: img.currentSrc || img.src || "",
                w: img.naturalWidth || img.width || 0,
                h: img.naturalHeight || img.height || 0,
                alt: img.alt || ""
              }))
              .filter(x =>
                x.src.startsWith("http") &&
                x.w >= 240 &&
                x.h >= 160 &&
                !/emoji|profile picture|ảnh đại diện/i.test(x.alt)
              )
              .sort((a,b) => (b.w*b.h) - (a.w*a.h))
            """
        )
        if result:
            return result[0]["src"]
    except Exception:
        pass
    return ""


def expand_see_more(article: Locator) -> None:
    patterns = [
        re.compile(r"^See more$", re.I),
        re.compile(r"^Xem thêm$", re.I),
    ]
    for pattern in patterns:
        try:
            buttons = article.get_by_role("button", name=pattern)
            count = min(buttons.count(), 3)
            for i in range(count):
                try:
                    buttons.nth(i).click(timeout=700)
                except Exception:
                    pass
        except Exception:
            pass


def extract_caption(article: Locator) -> str:
    # Selector này khá phổ biến trên giao diện Facebook Comet.
    selectors = [
        '[data-ad-comet-preview="message"]',
        'div[data-ad-preview="message"]',
    ]
    for sel in selectors:
        try:
            loc = article.locator(sel)
            if loc.count():
                text = normalize_ws(safe_inner_text(loc.first))
                if text:
                    return text
        except Exception:
            pass

    # Fallback: gom các div[dir=auto], loại các đoạn rất ngắn / UI.
    try:
        texts = article.locator('div[dir="auto"]').all_inner_texts()
    except Exception:
        texts = []

    bad_exact = {
        "like", "comment", "share", "send",
        "thích", "bình luận", "chia sẻ", "gửi",
        "see more", "xem thêm",
    }
    candidates = []
    for t in texts:
        t = normalize_ws(t)
        if not t or t.lower() in bad_exact:
            continue
        if len(t) < 12:
            continue
        if re.fullmatch(r"[\d.,]+\s*(K|M|B)?", t, flags=re.I):
            continue
        candidates.append(t)

    # Caption thường là đoạn dài nhất trong các text tự động.
    if candidates:
        return max(candidates, key=len)
    return ""


def extract_links(article: Locator) -> list[dict]:
    try:
        return article.locator("a[href]").evaluate_all(
            """
            as => as.map(a => ({
                href: a.href || "",
                text: (a.innerText || "").trim(),
                aria: a.getAttribute("aria-label") || "",
                title: a.getAttribute("title") || ""
            }))
            """
        )
    except Exception:
        return []


def choose_post_link(links: list[dict]) -> tuple[str, str]:
    for item in links:
        href = canonicalize_facebook_url(item.get("href", ""))
        if looks_like_post_url(href):
            date_text = (
                item.get("aria", "")
                or item.get("title", "")
                or item.get("text", "")
            )
            return href, normalize_ws(date_text)
    return "", ""


def choose_external_link(links: list[dict]) -> str:
    for item in links:
        href = unwrap_facebook_redirect(item.get("href", ""))
        if is_external_url(href):
            return href
    return ""


def infer_content_type(article: Locator, post_url: str, external_link: str, image_url: str) -> str:
    u = (post_url or "").lower()
    if "/reel/" in u:
        return "reel"
    if "/videos/" in u:
        return "video"

    try:
        if article.locator("video").count() > 0:
            return "video"
    except Exception:
        pass

    if image_url:
        # Facebook ảnh/carousel vẫn gom thành photo cho schema hiện tại.
        return "photo"

    if external_link:
        return "link"

    return "status"


def extract_counts(article: Locator) -> tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    text = safe_inner_text(article, timeout=1600)

    try:
        aria_text = " ".join(
            article.locator("[aria-label]").evaluate_all(
                "els => els.map(e => e.getAttribute('aria-label') || '').filter(Boolean)"
            )
        )
    except Exception:
        aria_text = ""

    combined = normalize_ws(text + " " + aria_text)

    reactions = find_metric(
        combined,
        [
            "reactions", "reaction",
            "likes", "like",
            "lượt cảm xúc", "lượt thích",
        ],
    )
    comments = find_metric(
        combined,
        ["comments", "comment", "bình luận"],
    )
    shares = find_metric(
        combined,
        ["shares", "share", "lượt chia sẻ", "chia sẻ"],
    )
    views = find_metric(
        combined,
        ["views", "view", "lượt xem"],
    )
    return reactions, comments, shares, views


def download_image(page: Page, url: str, folder: Path, stem: str) -> str:
    if not url:
        return ""
    folder.mkdir(parents=True, exist_ok=True)

    try:
        response = page.request.get(url, timeout=20_000)
        if not response.ok:
            return url

        content_type = (response.headers.get("content-type") or "").lower()
        ext = ".jpg"
        if "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"

        path = folder / f"{stem}{ext}"
        path.write_bytes(response.body())
        return str(path.resolve())
    except Exception:
        return url


def blank_analysis_fields() -> dict:
    return {
        "beauty_words_pct": "",
        "agency_words_pct": "",
        "experience_words_pct": "",
        "ai_text_prob": "",
        "beauty_objects_pct": "",
        "agency_visual_pct": "",
        "experience_visual_pct": "",
        "ai_image_prob": "",
        "brand_reputation_index": "",
    }


def extract_post(
    page: Page,
    article: Locator,
    target: Target,
    follower_count: Optional[int],
    collection_date: date,
    download_images: bool,
    image_dir: Path,
) -> Optional[dict]:
    expand_see_more(article)

    links = extract_links(article)
    post_url, raw_date_text = choose_post_link(links)
    if not post_url:
        return None

    post_id = extract_post_id(post_url)
    post_date = parse_fb_date(raw_date_text)

    caption = extract_caption(article)
    image_url = first_large_image(article)
    external_link = choose_external_link(links)
    content_type = infer_content_type(article, post_url, external_link, image_url)

    reactions, comments, shares, views = extract_counts(article)

    image_value = image_url
    if download_images and image_url:
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", post_id or str(abs(hash(post_url))))
        image_value = download_image(page, image_url, image_dir, safe_stem)

    row = {
        "STT": "",
        "post_id": post_id,
        "brand": target.brand,
        "category": target.category,
        "platform": "Facebook",
        "post_url": post_url,
        "post_date": post_date.isoformat() if post_date else "",
        "content_type": content_type,
        "caption_text": caption,
        "word_count": word_count(caption),
        "weekend": int(post_date.weekday() >= 5) if post_date else "",
        "external_link": external_link,
        "shares": shares if shares is not None else "",
        "likes_reactions": reactions if reactions is not None else "",
        "comments_count": comments if comments is not None else "",
        "views_count": views if views is not None else "",
        "follower_count": follower_count if follower_count is not None else "",
        "image_file_or_link": image_value,
        "days_since_published": (collection_date - post_date).days if post_date else "",
        **blank_analysis_fields(),
        "collected_by": target.collected_by,
        "collection_date": collection_date.isoformat(),
        "notes": target.notes,
        "target_date_window": target.target_date_window,
    }
    return row


def write_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, start=1):
        row["STT"] = i

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_targets(path: Path) -> list[Target]:
    targets: list[Target] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"brand", "category", "page_url", "target_date_window"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"targets CSV thiếu cột: {', '.join(sorted(missing))}")

        for r in reader:
            if not (r.get("page_url") or "").strip():
                continue
            targets.append(
                Target(
                    brand=(r.get("brand") or "").strip(),
                    category=(r.get("category") or "").strip(),
                    page_url=(r.get("page_url") or "").strip(),
                    target_date_window=(r.get("target_date_window") or "").strip(),
                    collected_by=(r.get("collected_by") or "").strip(),
                    notes=(r.get("notes") or "").strip(),
                )
            )
    return targets


def normalize_page_posts_url(page_url: str) -> str:
    url = page_url.rstrip("/")
    if "/posts" not in url and "profile.php" not in url:
        url += "/posts"
    return url


def ensure_logged_in(page: Page) -> None:
    """
    Mở Facebook và chờ người dùng hoàn tất login/2FA thủ công.

    Không tự điều hướng khỏi trang two_step_verification/checkpoint vì việc đó
    có thể làm mất flow xác thực đang diễn ra.
    """
    page.goto("https://www.facebook.com/", wait_until="domcontentloaded", timeout=60_000)
    time.sleep(2)

    def auth_pending() -> bool:
        url = (page.url or "").lower()

        auth_url_tokens = (
            "/login",
            "/two_step_verification/",
            "/checkpoint/",
            "/recover/",
        )
        if any(token in url for token in auth_url_tokens):
            return True

        for selector in ('input[name="email"]', 'input[name="pass"]'):
            try:
                loc = page.locator(selector)
                if loc.count() and loc.first.is_visible():
                    return True
            except Exception:
                pass

        return False

    if not auth_pending():
        print("Facebook: session đăng nhập đã sẵn sàng.")
        return

    print("\nFacebook yêu cầu đăng nhập/xác minh.")
    print("Hãy hoàn tất toàn bộ login + 2FA trực tiếp trong cửa sổ Chrome.")
    print("Không nhấn ENTER trong lúc vẫn còn ở URL /two_step_verification/ hoặc /checkpoint/.")

    while True:
        current_url = page.url
        print(f"\nURL hiện tại: {current_url}")

        if not auth_pending():
            print("Xác minh hoàn tất. Tiếp tục crawler...")
            time.sleep(2)
            return

        input(
            "Sau khi Facebook đã vào được trang chính/Page bình thường, "
            "nhấn ENTER để kiểm tra lại... "
        )
        time.sleep(1)


def crawl_target(
    page: Page,
    target: Target,
    *,
    max_scrolls: int,
    pause: float,
    max_posts: int,
    download_images: bool,
    image_root: Path,
    checkpoint_path: Path,
) -> list[dict]:
    start_date, end_date = parse_target_window(target.target_date_window)
    collection_date = date.today()

    print("\n" + "=" * 72)
    print(f"Brand: {target.brand}")
    print(f"Page : {target.page_url}")
    print(f"Window: {target.target_date_window}")
    print(f"Parsed: {start_date or '?'} -> {end_date or '?'}")
    print("=" * 72)

    page.goto(
        normalize_page_posts_url(target.page_url),
        wait_until="domcontentloaded",
        timeout=60_000,
    )
    time.sleep(3)

    follower_count = find_page_follower_count(page)
    print(f"Follower count: {follower_count if follower_count is not None else 'không đọc được'}")

    rows_by_key: dict[str, dict] = {}
    seen_page_keys: set[str] = set()
    oldest_seen: Optional[date] = None

    no_new_rounds = 0
    passed_start_rounds = 0

    for scroll_idx in range(1, max_scrolls + 1):
        try:
            articles = page.locator('div[role="article"]')
            count = articles.count()
        except Exception:
            count = 0

        new_this_round = 0

        for i in range(count):
            try:
                article = articles.nth(i)
                row = extract_post(
                    page,
                    article,
                    target,
                    follower_count,
                    collection_date,
                    download_images,
                    image_root / re.sub(r"[^A-Za-z0-9_-]+", "_", target.brand or "brand"),
                )
            except Exception:
                continue

            if not row:
                continue

            dedupe_key = row["post_id"] or row["post_url"]
            if not dedupe_key or dedupe_key in seen_page_keys:
                continue
            seen_page_keys.add(dedupe_key)

            pd: Optional[date] = None
            if row["post_date"]:
                try:
                    pd = date.fromisoformat(row["post_date"])
                except ValueError:
                    pd = None

            if pd:
                oldest_seen = pd if oldest_seen is None else min(oldest_seen, pd)

            # Chỉ đưa vào dataset nếu nằm trong window.
            in_window = True
            if pd and start_date and pd < start_date:
                in_window = False
            if pd and end_date and pd > end_date:
                in_window = False

            # Nếu không parse được ngày, vẫn giữ để người dùng kiểm tra thủ công,
            # nhưng đánh dấu notes.
            if pd is None:
                row["notes"] = normalize_ws(
                    (row.get("notes") or "")
                    + " | AUTO_CHECK: không parse được post_date"
                ).strip(" |")

            if in_window or pd is None:
                rows_by_key[dedupe_key] = row
                new_this_round += 1

                if max_posts and len(rows_by_key) >= max_posts:
                    break

        rows = sorted(
            rows_by_key.values(),
            key=lambda x: x.get("post_date") or "0000-00-00",
            reverse=True,
        )
        write_csv(rows, checkpoint_path)

        print(
            f"[{scroll_idx}/{max_scrolls}] "
            f"articles={count}, new={new_this_round}, "
            f"saved={len(rows_by_key)}, oldest={oldest_seen or '?'}"
        )

        if max_posts and len(rows_by_key) >= max_posts:
            print("Đã đạt --max-posts.")
            break

        if new_this_round == 0:
            no_new_rounds += 1
        else:
            no_new_rounds = 0

        if start_date and oldest_seen and oldest_seen < start_date:
            passed_start_rounds += 1
        else:
            passed_start_rounds = 0

        # Sau khi đã cuộn qua mốc bắt đầu vài vòng, dừng để tránh dư.
        if passed_start_rounds >= 3:
            print("Đã đi qua mốc bắt đầu target window. Dừng.")
            break

        # Facebook đôi khi hết bài/không load thêm.
        if no_new_rounds >= 12:
            print("Không thấy bài mới sau nhiều vòng cuộn. Dừng.")
            break

        # Cuộn gần một màn hình; dùng wheel để giống tương tác trình duyệt thông thường.
        try:
            page.mouse.wheel(0, 1600)
        except Exception:
            page.evaluate("window.scrollBy(0, 1600)")
        time.sleep(pause)

    return sorted(
        rows_by_key.values(),
        key=lambda x: x.get("post_date") or "0000-00-00",
        reverse=True,
    )


def build_single_target(args) -> Target:
    if not args.page_url:
        raise ValueError("Cần --page-url nếu không dùng --targets.")
    return Target(
        brand=args.brand or "",
        category=args.category or "",
        page_url=args.page_url,
        target_date_window=args.target_window or "",
        collected_by=args.collected_by or "",
        notes=args.notes or "",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Crawl public Facebook Page posts bằng Playwright."
    )
    parser.add_argument("--targets", help="CSV danh sách nhiều Page.")
    parser.add_argument("--page-url", help="URL Facebook Page cho chế độ 1 Page.")
    parser.add_argument("--brand", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--target-window", default="")
    parser.add_argument("--collected-by", default="")
    parser.add_argument("--notes", default="")

    parser.add_argument("--output", default="facebook_dataset.csv")
    parser.add_argument("--profile-dir", default=".fb_chrome_profile")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-scrolls", type=int, default=500)
    parser.add_argument("--max-posts", type=int, default=0, help="0 = không giới hạn.")
    parser.add_argument("--pause", type=float, default=1.5)
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--image-dir", default="facebook_images")

    args = parser.parse_args()

    targets = load_targets(Path(args.targets)) if args.targets else [build_single_target(args)]
    if not targets:
        print("Không có target nào.", file=sys.stderr)
        return 2

    output_path = Path(args.output)
    all_rows: list[dict] = []
    global_keys: set[str] = set()

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(Path(args.profile_dir).resolve()),
            channel="chrome",
            headless=args.headless,
            viewport={"width": 1440, "height": 1000},
            locale="en-US",
            args=["--start-maximized"],
        )
        page = context.pages[0] if context.pages else context.new_page()

        ensure_logged_in(page)

        for index, target in enumerate(targets, start=1):
            checkpoint = output_path.with_name(
                f"{output_path.stem}.checkpoint_{index}{output_path.suffix}"
            )
            rows = crawl_target(
                page,
                target,
                max_scrolls=args.max_scrolls,
                pause=max(args.pause, 0.5),
                max_posts=max(args.max_posts, 0),
                download_images=args.download_images,
                image_root=Path(args.image_dir),
                checkpoint_path=checkpoint,
            )

            for row in rows:
                key = f"{row.get('brand','')}|{row.get('post_id') or row.get('post_url')}"
                if key not in global_keys:
                    global_keys.add(key)
                    all_rows.append(row)

            write_csv(all_rows, output_path)
            print(f"Đã cập nhật: {output_path.resolve()}")

        context.close()

    # Sort final theo brand rồi ngày giảm dần.
    all_rows.sort(
        key=lambda x: (x.get("brand") or "", x.get("post_date") or ""),
        reverse=True,
    )
    write_csv(all_rows, output_path)

    print("\nHoàn tất.")
    print(f"Tổng số dòng: {len(all_rows)}")
    print(f"Output: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
