from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Frame
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from llm_engine import LLMEngine
from models import FieldMeta, FieldValue, FormValues, RawField

# Type alias for page-or-frame context
AnyContext = Any  # Page | Frame — both share .locator() API


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _load_dotenv_if_present(path: str = ".env") -> None:
    try:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        return


def _safe_print_json(title: str, obj: Any) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _click_if_exists(page, patterns: List[str], timeout_ms: int = 2500) -> bool:
    for pat in patterns:
        try:
            loc = page.get_by_role("button", name=re.compile(pat, re.I))
            if loc.count() > 0 and loc.first.is_visible():
                loc.first.click(timeout=timeout_ms)
                return True
        except PlaywrightError:
            pass
        try:
            loc = page.get_by_text(re.compile(pat, re.I), exact=False)
            if loc.count() > 0 and loc.first.is_visible():
                loc.first.click(timeout=timeout_ms)
                return True
        except PlaywrightError:
            pass
    return False


def _visible_forms_count(page) -> int:
    try:
        return page.locator("form:visible").count()
    except PlaywrightError:
        return 0


def _submission_success_signal(page) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    url = page.url or ""
    if re.search(r"[?&]step=application\b", url, re.I):
        reasons.append("url_still_step=application")
    else:
        reasons.append("url_not_step=application")
    try:
        body_text = page.locator("body").inner_text(timeout=2000)
    except PlaywrightError:
        body_text = ""
    if re.search(r"\bthank you\b|\bapplication received\b|\bwe received\b|\bsubmitted\b|\bthanks for applying\b", body_text, re.I):
        reasons.append("confirmation_text_visible")
    else:
        reasons.append("no_confirmation_text_visible")
    if _visible_forms_count(page) == 0:
        reasons.append("no_visible_form")
    else:
        reasons.append("form_still_visible")
    positives = 0
    positives += 1 if "url_not_step=application" in reasons else 0
    positives += 1 if "confirmation_text_visible" in reasons else 0
    positives += 1 if "no_visible_form" in reasons else 0
    return positives >= 2, reasons


def _try_enter_application(page) -> None:
    if _visible_forms_count(page) > 0:
        return
    patterns = [r"\bapply\b", r"apply now", r"start application", r"continue", r"get started"]
    clicked = _click_if_exists(page, patterns)
    if clicked:
        try:
            page.wait_for_load_state("networkidle", timeout=20000)
        except PlaywrightTimeoutError:
            pass


def _wait_for_any_field(ctx: AnyContext, timeout_ms: int = 12000) -> bool:
    """Returns True if any field appeared. Works on page or frame."""
    selectors = [
        "input:not([type=hidden]):not([type=submit]):not([type=button])",
        "textarea",
        "select",
        "[role='textbox']",
        "[role='combobox']",
        "[contenteditable='true']",
    ]
    combined = ", ".join(selectors)
    try:
        ctx.wait_for_selector(combined, state="visible", timeout=timeout_ms)
        return True
    except PlaywrightError:
        return False


# ---------------------------------------------------------------------------
# Label extraction helpers — all accept ctx (page or frame)
# ---------------------------------------------------------------------------

def _label_for_id(ctx: AnyContext, element_id: str) -> str:
    if not element_id:
        return ""
    try:
        lab = ctx.locator(f"label[for='{element_id}']").first
        if lab.count() and lab.is_visible():
            return _norm(lab.inner_text(timeout=1000))
    except PlaywrightError:
        pass
    return ""


# XPath patterns tried in order for closest-label lookup
_LABEL_XPATHS = [
    "ancestor::label[1]",
    "preceding-sibling::label[1]",
    "ancestor::div[1]/label[1]",
    "ancestor::li[1]/label[1]",
    "ancestor::fieldset[1]/legend[1]",
    # preceding sibling with non-empty text (not another input)
    "preceding-sibling::*[not(self::input)][not(self::textarea)][not(self::select)][normalize-space()][1]",
    # parent's preceding sibling with text (e.g. label div before input div)
    "parent::*/preceding-sibling::*[normalize-space()][1]",
    # first text-bearing child of nearest ancestor div (React-style containers)
    "ancestor::div[1]/*[not(self::input)][not(self::textarea)][not(self::select)][normalize-space()][1]",
]


def _closest_label_text(ctx: AnyContext, selector: str) -> str:
    try:
        handle = ctx.locator(selector).first
        if handle.count() == 0:
            return ""
        for xpath in _LABEL_XPATHS:
            try:
                el = handle.locator(f"xpath={xpath}").first
                if el.count() and el.is_visible():
                    text = _norm(el.inner_text(timeout=800))
                    if text and len(text) < 160:
                        return text
            except PlaywrightError:
                continue
    except PlaywrightError:
        pass
    return ""


def _label_for_aria_labelledby(ctx: AnyContext, aria_labelledby: str) -> str:
    """Handle space-separated list of IDs in aria-labelledby."""
    if not aria_labelledby:
        return ""
    parts = [x for x in re.split(r"\s+", aria_labelledby.strip()) if x]
    texts: List[str] = []
    for ref in parts:
        try:
            el = ctx.locator(f"#{ref}").first
            if el.count():
                t = _norm(el.inner_text(timeout=800))
                if t:
                    texts.append(t)
        except PlaywrightError:
            continue
    return " ".join(texts)


def _get_select_options_for_locator(loc) -> List[str]:
    try:
        opts = loc.locator("option").all()
        out: List[str] = []
        for o in opts:
            try:
                t = _norm(o.inner_text(timeout=400))
            except PlaywrightError:
                t = ""
            if t:
                out.append(t)
        seen: set = set()
        uniq: List[str] = []
        for x in out:
            xl = x.lower()
            if xl not in seen:
                seen.add(xl)
                uniq.append(x)
        return uniq[:80]
    except PlaywrightError:
        return []


def _get_combobox_options(ctx: AnyContext, loc) -> List[str]:
    """Safely open a custom combobox, read [role=option] items, then close it."""
    try:
        loc.click(timeout=800)
        ctx.wait_for_selector("[role='option']:visible", timeout=1200)
        raw = ctx.locator("[role='option']:visible").all_inner_texts()
        try:
            loc.press("Escape")
        except PlaywrightError:
            pass
        return [_norm(t) for t in raw if _norm(t)][:60]
    except PlaywrightError:
        try:
            loc.press("Escape")
        except PlaywrightError:
            pass
        return []


# ---------------------------------------------------------------------------
# Frame traversal
# ---------------------------------------------------------------------------

def _count_visible_fields(ctx: AnyContext) -> int:
    count = 0
    for sel in [
        "input:not([type=hidden]):not([type=submit]):not([type=button]):visible",
        "textarea:visible",
        "select:visible",
        "[role='textbox']:visible",
        "[role='combobox']:visible",
    ]:
        try:
            count += ctx.locator(sel).count()
        except PlaywrightError:
            pass
    return count


def _pick_best_context(page) -> Tuple[AnyContext, str]:
    """
    Returns (context, label). If a child frame has more visible fields than the
    page, use that frame for scraping and filling.
    """
    page_count = _count_visible_fields(page)
    best_ctx: AnyContext = page
    best_label = f"page({page.url[:80]})"
    best_count = page_count

    for frame in page.frames:
        try:
            if frame is page.main_frame:
                continue
            url = frame.url or ""
            if not url or url in ("about:blank", "") or url.startswith("data:"):
                continue
            c = _count_visible_fields(frame)
            print(f"  [frame] {url[:80]} → {c} visible fields")
            if c > best_count:
                best_count = c
                best_ctx = frame
                best_label = f"frame({url[:80]})"
        except PlaywrightError:
            continue

    if best_ctx is not page:
        print(f"[context] Switched to {best_label} ({best_count} fields vs page {page_count})")
    else:
        print(f"[context] Using {best_label} ({best_count} fields)")
    return best_ctx, best_label


# ---------------------------------------------------------------------------
# Field scraping
# ---------------------------------------------------------------------------

def scrape_fields(ctx: AnyContext, step: int, ctx_label: str = "page") -> List[RawField]:
    """
    Scrape visible form fields from ctx (page or frame).
    Returns deduplicated RawField list.
    """
    fields: List[RawField] = []

    selectors = [
        ("input", "input"),
        ("textarea", "textarea"),
        ("select", "select"),
        ("role_textbox", "[role='textbox']"),
        ("role_combobox", "[role='combobox']"),
        ("contenteditable", "[contenteditable='true']"),
    ]

    for tag, sel in selectors:
        try:
            count = ctx.locator(sel).count()
        except PlaywrightError:
            continue

        for idx in range(count):
            loc = ctx.locator(sel).nth(idx)
            try:
                visible = loc.is_visible()
                if not visible:
                    if tag != "input":
                        continue
                    t = (loc.get_attribute("type") or "").lower()
                    if t != "file":
                        continue
            except PlaywrightError:
                continue

            try:
                element_id = loc.get_attribute("id") or None
                name = loc.get_attribute("name") or None
                placeholder = loc.get_attribute("placeholder") or ""
                aria_label = loc.get_attribute("aria-label") or ""
                aria_labelledby = loc.get_attribute("aria-labelledby") or ""
                aria_describedby = loc.get_attribute("aria-describedby") or ""
                required = bool(
                    loc.get_attribute("required") is not None
                    or loc.get_attribute("aria-required") == "true"
                )
                if tag == "input":
                    html_type = (loc.get_attribute("type") or "text").lower()
                elif tag in {"textarea", "select"}:
                    html_type = tag
                else:
                    html_type = "text"
                disabled = loc.get_attribute("disabled") is not None
                readonly = loc.get_attribute("readonly") is not None

                if disabled:
                    continue

                # Skip this input if it is a search box inside a combobox/listbox widget
                if html_type in {"text", "search"} and not required:
                    try:
                        inside_widget = loc.locator(
                            "xpath=ancestor::*[@role='combobox' or @role='listbox'][1]"
                        ).count() > 0
                        if inside_widget:
                            continue
                    except PlaywrightError:
                        pass

                # Build selector hint
                if element_id:
                    selector_hint = f"#{element_id}"
                elif name:
                    if tag in {"input", "textarea", "select"}:
                        selector_hint = f"{tag}[name='{name}']"
                    else:
                        base = sel.replace(":visible", "")
                        selector_hint = f"{base}[name='{name}']"
                else:
                    selector_hint = f"{sel} >> nth={idx}"

                # Label resolution priority:
                # 1. <label for="id">
                # 2. Ancestor/sibling heuristics
                # 3. aria-labelledby (multi-ID)
                # 4. aria-label
                # 5. aria-describedby (fallback text)
                # 6. placeholder
                label = _label_for_id(ctx, element_id or "")
                if not label:
                    label = _closest_label_text(ctx, selector_hint)
                if not label and aria_labelledby:
                    label = _label_for_aria_labelledby(ctx, aria_labelledby)
                if not label and aria_label:
                    label = _norm(aria_label)
                if not label and aria_describedby:
                    label = _label_for_aria_labelledby(ctx, aria_describedby)
                if not label:
                    label = _norm(placeholder)

                # Gather options
                options: List[str] = []
                if tag == "select":
                    options = _get_select_options_for_locator(loc)
                elif tag == "role_combobox" and label:
                    # Best-effort: open dropdown and read options
                    options = _get_combobox_options(ctx, loc)

                fields.append(
                    RawField(
                        tag=("input" if tag.startswith("role_") or tag == "contenteditable" else tag),
                        html_type=html_type,
                        id=element_id,
                        name=name,
                        placeholder=_norm(placeholder),
                        label=label,
                        aria_label=_norm(aria_label),
                        required=required,
                        options=options,
                        step=step,
                        selector_hint=selector_hint,
                        extra={"readonly": readonly, "aria_labelledby": aria_labelledby, "source_tag": tag},
                    )
                )
            except PlaywrightError:
                continue

    # Filter obvious non-user fields
    filtered: List[RawField] = []
    skipped: List[str] = []
    for f in fields:
        if f.html_type in {"hidden", "submit", "button", "image", "reset"}:
            skipped.append(f"skip hidden/button: {f.selector_hint}")
            continue
        if (f.name or "").lower() in {"csrf", "token", "__requestverificationtoken"}:
            skipped.append(f"skip csrf: {f.name}")
            continue
        label_l = (f.label or "").lower()
        aria_l = (f.aria_label or "").lower()
        ph_l = (f.placeholder or "").lower()
        name_l = (f.name or "").lower()
        if not f.required and (
            f.html_type in {"search"}
            or label_l == "search"
            or aria_l == "search"
            or ph_l == "search"
            or name_l in {"search", "q", "query"}
        ):
            skipped.append(f"skip search: {f.selector_hint}")
            continue
        filtered.append(f)

    if skipped:
        print(f"[scrape/{ctx_label}] Skipped {len(skipped)} helper fields: {skipped[:5]}")

    # Deduplicate by (tag, id, name, selector_hint)
    seen: set = set()
    uniq: List[RawField] = []
    for f in filtered:
        k = (f.tag, f.id or "", f.name or "", f.selector_hint or "")
        if k in seen:
            continue
        seen.add(k)
        uniq.append(f)

    print(f"[scrape/{ctx_label}] Found {len(uniq)} fields on step {step}")
    return uniq


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

def llm_structure_fields(llm: LLMEngine, raw_fields: List[RawField]) -> Tuple[List[FieldMeta], Dict[str, Any]]:
    system = (
        "You convert raw HTML form fields into a clean structured schema for job applications. "
        "Return ONLY valid JSON — no markdown, no code fences. "
        "Output EXACTLY: {\"fields\": [<FieldMeta>, ...]}. "
        "FieldMeta keys: field_label (string), field_type (one of: text email phone url number date textarea select radio checkbox file unknown), "
        "html_type (string), id (string|null), name (string|null), required (bool), options (list[string]), description (string), selector_hint (string). "
        "Prefer human-friendly field_label from label/aria/placeholder/name."
    )
    user = json.dumps([f.model_dump() for f in raw_fields], ensure_ascii=False)

    from pydantic import create_model

    Wrapper = create_model("FieldMetaList", fields=(List[FieldMeta], ...))
    parsed, usage = llm.chat_json(system=system, user=user, schema=Wrapper, max_output_tokens=1800)
    return parsed.fields, usage


def _heuristic_value(label: str, field_type: str, options: List[str], user_info: str) -> str:
    """Deterministic fallback value derived from user_info string."""
    label_l = label.lower()

    def _extract(pattern: str) -> str:
        m = re.search(pattern, user_info, re.I)
        return m.group(1).strip() if m else ""

    def _opt(desired: str) -> str:
        if options:
            return _best_option_match(options, desired) or desired
        return desired

    if re.search(r"\bfirst\b.{0,10}\bname\b", label_l):
        n = _extract(r"Name:\s*([^\.\,]+)")
        return (n.split()[0] if n else "") or "Birender"
    if re.search(r"\blast\b.{0,10}\bname\b", label_l):
        n = _extract(r"Name:\s*([^\.\,]+)")
        parts = n.split() if n else []
        return (parts[-1] if len(parts) > 1 else parts[0] if parts else "") or "Singh"
    if re.search(r"\bfull.{0,6}name\b|^name$", label_l):
        return _extract(r"Name:\s*([^\.\,]+)") or "Birender Singh"
    if "email" in label_l:
        return _extract(r"Email:\s*(\S+@\S+)") or "birender1332.11@gmail.com"
    if re.search(r"\bphone\b|\bmobile\b|\bcell\b", label_l):
        return _extract(r"Phone[^:]*:\s*([^\.\,\n]+)") or "+1 (669) 214 9864"
    if "linkedin" in label_l:
        return _extract(r"LinkedIn:\s*(\S+)") or "https://www.linkedin.com/in/singhbirender/"
    if re.search(r"\bgithub\b|\bwebsite\b|\bportfolio\b", label_l):
        return _extract(r"Website:\s*(\S+)") or "https://github.com/IamBirender"
    if re.search(r"\bcity\b|\blocation\b", label_l):
        return _extract(r"Location:\s*([^\.\,]+)") or "San Jose, CA"
    if re.search(r"\bstate\b", label_l):
        return _opt("California")
    if re.search(r"\bcountry\b", label_l):
        return _opt("United States")
    if re.search(r"\bzip\b|\bpostal\b", label_l):
        return _extract(r"Zip[^:]*:\s*(\S+)") or "95110"
    if re.search(r"\bgender\b", label_l):
        return _opt(_extract(r"Gender:\s*([^\.\,]+)") or "Male")
    if re.search(r"\brace\b|\bethnicity\b", label_l):
        return _opt(_extract(r"Race:\s*([^\.\,]+)") or "Asian")
    if re.search(r"\bhispanic\b|\blatino\b", label_l):
        return _opt(_extract(r"Hispanic[^:]*:\s*([^\.\,]+)") or "No")
    if re.search(r"\bveteran\b|\bmilitary\b", label_l):
        return _opt(_extract(r"Veteran[^:]*:\s*([^\.\,]+)") or "No")
    if re.search(r"\bdisabilit\b", label_l):
        return _opt(_extract(r"Disability:\s*([^\.\,]+)") or "No")
    if re.search(r"\bauthori[sz]ed\b|\blegal\b.{0,15}\bwork\b", label_l):
        return _opt(_extract(r"Legally Auth[^:]*:\s*([^\.\,]+)") or "Yes")
    if re.search(r"\bvisa\b|\bsponsorship\b", label_l):
        return _opt("No")
    if re.search(r"\byears.{0,15}experience\b|\bexperience.{0,15}years\b", label_l):
        return _extract(r"Experience:\s*([^\.\,]+)") or "8"
    if re.search(r"\bhear\b|\bsource\b|\breferral\b", label_l):
        return _opt("LinkedIn")
    if re.search(r"\bpronoun\b", label_l):
        return _opt(_extract(r"Pronouns:\s*([^\.\,]+)") or "He/Him")
    if re.search(r"\bsalary\b|\bcompensation\b", label_l):
        return "160000"
    if re.search(r"\bstart.{0,10}date\b|\bavailability\b", label_l):
        return "2 weeks"
    if field_type == "email":
        return _extract(r"Email:\s*(\S+@\S+)") or "birender1332.11@gmail.com"
    if field_type == "phone":
        return _extract(r"Phone[^:]*:\s*([^\.\,\n]+)") or "+1 (669) 214 9864"
    if field_type == "textarea":
        return (
            "I am excited to apply for this role. My 8+ years of experience in AI and software "
            "engineering align well with your requirements. I look forward to contributing to your team."
        )
    if field_type == "select" and options:
        return options[0]
    if field_type in {"checkbox", "radio"}:
        return "yes"
    return ""


def _heuristic_values(metas: List[FieldMeta], user_info: str) -> FormValues:
    result: List[FieldValue] = []
    for m in metas:
        v = _heuristic_value(m.field_label, m.field_type, m.options, user_info)
        if not v:
            v = "N/A"
        result.append(FieldValue(field_label=m.field_label, value=v))
    return FormValues(fields=result)


def _parse_form_values(obj: Any, metas: List[FieldMeta], user_info: str) -> FormValues:
    """
    Accept both JSON shapes robustly:
      Shape A: {"fields": [{"field_label": "...", "value": "..."}, ...]}
      Shape B: {"Label": "Value", ...}  (flat mapping)
    Falls back to heuristics for any missing/empty values.
    """
    if not isinstance(obj, dict):
        print("[values] LLM returned non-dict; using heuristic fallback.")
        return _heuristic_values(metas, user_info)

    field_values: List[FieldValue] = []

    # Shape A
    if "fields" in obj and isinstance(obj.get("fields"), list):
        try:
            parsed = FormValues.model_validate(obj)
            field_values = list(parsed.fields)
        except Exception as exc:
            print(f"[values] Shape-A validation error ({exc}); trying shape-B.")
            field_values = []

    # Shape B (flat mapping) — also used as fallback if Shape A fails
    if not field_values:
        excluded = {"fields", "user_info", "schema", "properties"}
        mapping = {
            str(k).strip(): str(v).strip()
            for k, v in obj.items()
            if k not in excluded and v is not None and str(v).strip()
        }
        if mapping:
            for m in metas:
                label = m.field_label.strip()
                label_l = label.lower()
                v = mapping.get(label, "") or mapping.get(label_l, "")
                if not v:
                    for k, kv in mapping.items():
                        if label_l in k.lower() or k.lower() in label_l:
                            v = kv
                            break
                if not v:
                    v = _heuristic_value(label, m.field_type, m.options, user_info)
                field_values.append(FieldValue(field_label=label, value=v or "N/A"))
        else:
            print("[values] LLM returned empty mapping; using heuristic fallback.")
            return _heuristic_values(metas, user_info)

    # Patch empty / N/A values with heuristics
    result: List[FieldValue] = []
    for fv in field_values:
        v = (fv.value or "").strip()
        if not v or v.lower() == "n/a":
            meta = next(
                (m for m in metas if m.field_label.strip().lower() == fv.field_label.strip().lower()),
                None,
            )
            if meta:
                v = _heuristic_value(meta.field_label, meta.field_type, meta.options, user_info) or v or "N/A"
        result.append(FieldValue(field_label=fv.field_label, value=v or "N/A"))

    # Ensure every meta has an entry
    covered = {fv.field_label.strip().lower() for fv in result}
    for m in metas:
        if m.field_label.strip().lower() not in covered:
            v = _heuristic_value(m.field_label, m.field_type, m.options, user_info) or "N/A"
            result.append(FieldValue(field_label=m.field_label, value=v))

    return FormValues(fields=result)


def llm_generate_values(
    llm: LLMEngine, metas: List[FieldMeta], user_info: str
) -> Tuple[FormValues, Dict[str, Any]]:
    system = (
        "You generate values for job application form fields.\n"
        "CRITICAL: Output ONLY a single valid JSON object in EXACTLY this schema — no markdown, no code fences:\n"
        '{"fields": [{"field_label": "<exact label>", "value": "<string>"}, ...]}\n'
        "Rules:\n"
        "- Include EVERY field from the input list. Do NOT skip any.\n"
        "- field_label MUST match the input field_label exactly.\n"
        "- value MUST NOT be null, empty string, or 'N/A' unless truly unknown.\n"
        "- Use user_info as primary source for names, email, phone, location, etc.\n"
        "- For select/radio with options: pick the closest option from the options list.\n"
        "- For checkboxes: use 'yes' or 'no'.\n"
        "- For textareas without clear intent: write a short professional sentence.\n"
    )
    payload = {"user_info": user_info, "fields": [m.model_dump() for m in metas]}
    user_msg = json.dumps(payload, ensure_ascii=False)

    try:
        obj, usage = llm.chat_json_object(system=system, user=user_msg, max_output_tokens=2000)
        return _parse_form_values(obj, metas, user_info), usage
    except Exception as exc:
        print(f"[values] LLM call failed ({exc}); using heuristic fallback.")
        return _heuristic_values(metas, user_info), {}


# ---------------------------------------------------------------------------
# Field location and form filling — accept ctx (page or frame)
# ---------------------------------------------------------------------------

def _locate_field(ctx: AnyContext, meta: FieldMeta):
    """Return a Playwright locator for the field, or None if not found."""
    # 1. By ID
    if meta.id:
        loc = ctx.locator(f"#{meta.id}")
        if loc.count():
            return loc.first
    # 2. By name
    if meta.name:
        loc = ctx.locator(f"[name='{meta.name}']")
        if loc.count():
            return loc.first
    # 3. By selector_hint (scraped during field discovery)
    if meta.selector_hint:
        try:
            loc = ctx.locator(meta.selector_hint)
            if loc.count():
                return loc.first
        except PlaywrightError:
            pass
    # 4. By label text
    label = _norm(meta.field_label)
    if label:
        try:
            lab = ctx.get_by_label(re.compile(re.escape(label), re.I))
            if lab.count():
                return lab.first
        except PlaywrightError:
            pass
        try:
            lab2 = ctx.get_by_text(re.compile(re.escape(label), re.I), exact=False)
            if lab2.count():
                candidate = lab2.first.locator(
                    "xpath=following::input[1] | following::textarea[1] | following::select[1]"
                )
                if candidate.count():
                    return candidate.first
        except PlaywrightError:
            pass
    return None


def _best_option_match(options: List[str], desired: str) -> Optional[str]:
    if not options:
        return None
    d = _norm(desired).lower()
    if not d:
        return options[0]
    for o in options:
        if _norm(o).lower() == d:
            return o
    for o in options:
        if d in _norm(o).lower() or _norm(o).lower() in d:
            return o
    if d in {"yes", "y", "true"}:
        for o in options:
            if _norm(o).lower() in {"yes", "y", "true"}:
                return o
    if d in {"no", "n", "false"}:
        for o in options:
            if _norm(o).lower() in {"no", "n", "false"}:
                return o
    return options[0]


def fill_form(ctx: AnyContext, metas: List[FieldMeta], values: FormValues) -> None:
    """Fill fields in ctx (page or frame)."""
    value_map: Dict[str, str] = {}
    for fv in values.fields:
        key = fv.field_label.strip().lower()
        if key not in value_map:  # first occurrence wins
            value_map[key] = fv.value

    for m in metas:
        desired = value_map.get(m.field_label.strip().lower(), "") or "N/A"
        loc = _locate_field(ctx, m)
        if loc is None:
            print(f"  [fill] Could not locate: {m.field_label!r}")
            continue

        html_type = (m.html_type or "").lower()
        ftype = (m.field_type or "unknown").lower()

        try:
            if ftype == "file" or html_type == "file":
                candidate_path = desired.strip().strip('"').strip("'")
                if not candidate_path or not os.path.exists(candidate_path):
                    label_l = _norm(m.field_label).lower()
                    if any(k in label_l for k in ["resume", "cv"]):
                        candidate_path = os.getenv("RESUME_PATH", "").strip()
                    elif "cover" in label_l and "letter" in label_l:
                        candidate_path = os.getenv("COVER_LETTER_PATH", "").strip()
                if candidate_path and os.path.exists(candidate_path):
                    try:
                        loc.set_input_files(candidate_path, timeout=5000)
                    except PlaywrightError:
                        if m.id:
                            ctx.locator(f"#{m.id}").set_input_files(candidate_path, timeout=5000)
                        elif m.name:
                            ctx.locator(f"[name='{m.name}']").set_input_files(candidate_path, timeout=5000)
                continue

            try:
                if not loc.is_visible():
                    continue
            except PlaywrightError:
                continue

            if ftype == "checkbox" or html_type == "checkbox":
                v = _norm(desired).lower()
                if v in {"yes", "y", "true", "1", "checked", "on", "agree", "i agree"} or m.required:
                    try:
                        loc.check(timeout=1500)
                    except PlaywrightError:
                        pass
                continue

            if ftype == "radio" or html_type == "radio":
                try:
                    loc.check(timeout=1500)
                except PlaywrightError:
                    pass
                continue

            is_select = ftype == "select"
            if not is_select:
                try:
                    is_select = loc.evaluate("el => el.tagName.toLowerCase()") == "select"
                except PlaywrightError:
                    pass

            if is_select:
                opts: List[str] = []
                try:
                    opts = [_norm(t) for t in loc.locator("option").all_inner_texts() if _norm(t)]
                except PlaywrightError:
                    opts = m.options or []
                choice = _best_option_match(opts, desired) or desired
                try:
                    loc.select_option(label=choice, timeout=2000)
                except PlaywrightError:
                    try:
                        loc.select_option(value=choice, timeout=2000)
                    except PlaywrightError:
                        try:
                            loc.select_option(index=1, timeout=2000)
                        except PlaywrightError:
                            pass
                continue

            # text / textarea / email / url / number / etc.
            try:
                loc.fill(desired, timeout=2000)
            except PlaywrightError:
                try:
                    loc.click(timeout=1500)
                    loc.press("Control+A")
                    loc.type(desired, delay=10)
                except PlaywrightError:
                    pass

        except PlaywrightError:
            continue


# ---------------------------------------------------------------------------
# Navigation helpers (always use top-level page)
# ---------------------------------------------------------------------------

def _find_action(page) -> str:
    submit_pats = [r"\bsubmit\b", r"send application", r"finish", r"complete application", r"apply\b"]
    next_pats = [r"\bnext\b", r"\bcontinue\b", r"\breview\b", r"\bproceed\b"]

    for pat in submit_pats:
        try:
            btn = page.get_by_role("button", name=re.compile(pat, re.I))
            if btn.count() and btn.first.is_visible():
                return "submit"
        except PlaywrightError:
            pass
        try:
            inp = page.locator("input[type='submit']:visible")
            if inp.count():
                return "submit"
        except PlaywrightError:
            pass

    for pat in next_pats:
        try:
            btn = page.get_by_role("button", name=re.compile(pat, re.I))
            if btn.count() and btn.first.is_visible():
                return "next"
        except PlaywrightError:
            pass
        try:
            a = page.get_by_role("link", name=re.compile(pat, re.I))
            if a.count() and a.first.is_visible():
                return "next"
        except PlaywrightError:
            pass

    return ""


def _click_action(page, action: str) -> bool:
    if action == "submit":
        return _click_if_exists(page, [r"\bsubmit\b", r"send application", r"finish", r"complete", r"\bapply\b"], timeout_ms=5000)
    if action == "next":
        return _click_if_exists(page, [r"\bnext\b", r"\bcontinue\b", r"\breview\b", r"\bproceed\b"], timeout_ms=5000)
    return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous job application bot (Playwright + Pydantic + LLM).")
    parser.add_argument("url", help="Job application URL")
    parser.add_argument("--headed", action="store_true", help="Run with visible browser")
    parser.add_argument("--keep-open", action="store_true", help="Keep browser open after submission attempt")
    args = parser.parse_args()

    _load_dotenv_if_present()

    user_info: str = (
        "Name: Birender Singh. "
        "Email: birender1332.11@gmail.com. "
        "Phone number: +1 (669) 214 9864. "
        "LinkedIn: https://www.linkedin.com/in/singhbirender/. "
        "Website: https://github.com/IamBirender. "
        "Date of birth: 15/12/1992. "
        "Experience: 8+. "
        "Location: San Jose, California, United States. "
        "Legally Authorised to work in USA: Yes. Need Work VISA: No. "
        "Disability: No. Gender: Male. Race: Asian. Veteran Status: No. "
        "Zip Code: 95110. "
        "How did you hear about this opportunity?: LinkedIn. "
        "Are you Hispanic/Latino?: No. "
        "Pronouns: He/Him. "
        "Resume_path: C:/Users/brijesh/OneDrive/Desktop/Auto_apply 2.0/Birender_Singh_Senior_AI_Engineer_-_AI_Platform_ClickUp.pdf. "
    )

    llm = LLMEngine()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        context = browser.new_context()
        page = context.new_page()

        print(f"Navigating to: {args.url}")
        page.goto(args.url, wait_until="domcontentloaded", timeout=60000)
        try:
            page.wait_for_load_state("networkidle", timeout=25000)
        except PlaywrightTimeoutError:
            pass

        _try_enter_application(page)

        max_steps = 10
        step = 0
        submitted = False

        while step < max_steps:
            step += 1
            print(f"\n--- Step {step} ---")
            try:
                page.wait_for_timeout(800)
            except PlaywrightError:
                pass

            # Wait for fields on page first; if nothing appears check frames
            found_on_page = _wait_for_any_field(page, timeout_ms=10000)

            # Try scraping page first
            raw_fields = scrape_fields(page, step=step, ctx_label="page")
            active_ctx: AnyContext = page
            ctx_label = "page"

            if not raw_fields:
                print("[main] Page has no fields — checking frames...")
                active_ctx, ctx_label = _pick_best_context(page)
                if active_ctx is not page:
                    _wait_for_any_field(active_ctx, timeout_ms=5000)
                    raw_fields = scrape_fields(active_ctx, step=step, ctx_label=ctx_label)

            raw_dump = [f.model_dump() for f in raw_fields]
            _safe_print_json(f"Raw scraped fields [{ctx_label}]", raw_dump)

            if not raw_fields:
                action = _find_action(page)
                if action and _click_action(page, action):
                    try:
                        page.wait_for_load_state("networkidle", timeout=20000)
                    except PlaywrightTimeoutError:
                        pass
                    if action == "submit":
                        submitted = True
                        break
                    continue
                print("No fields found and no action buttons. Stopping.")
                break

            # Structure fields via LLM
            try:
                metas, usage_struct = llm_structure_fields(llm, raw_fields)
                # Carry selector_hint from raw → meta
                for meta, raw in zip(metas, raw_fields):
                    if not meta.selector_hint and raw.selector_hint:
                        meta.selector_hint = raw.selector_hint
                    if not meta.id and raw.id:
                        meta.id = raw.id
                    if not meta.name and raw.name:
                        meta.name = raw.name
                _safe_print_json("Structured FieldMeta", [m.model_dump() for m in metas])
                print(f"LLM tokens (structure): {usage_struct}")
            except Exception as exc:
                print(f"LLM structure failed ({exc}). Using best-effort metadata.")
                metas = []
                for rf in raw_fields:
                    label = rf.label or rf.aria_label or rf.placeholder or rf.name or rf.id or "Field"
                    ftype = "select" if rf.tag == "select" else ("textarea" if rf.tag == "textarea" else "text")
                    metas.append(
                        FieldMeta(
                            field_label=_norm(label),
                            field_type=ftype,
                            html_type=rf.html_type or rf.tag,
                            id=rf.id,
                            name=rf.name,
                            required=rf.required,
                            options=rf.options,
                            description="best-effort fallback",
                            selector_hint=rf.selector_hint,
                        )
                    )

            # Generate values via LLM (with robust fallback)
            print(f"\n[values] Generating values for {len(metas)} fields...")
            values, usage_values = llm_generate_values(llm, metas, user_info)
            _safe_print_json("Generated FormValues", values.model_dump())
            print(f"LLM tokens (values): {usage_values}")

            # Fill fields in the active context (page or frame)
            fill_form(active_ctx, metas, values)

            # Navigation — always on top-level page
            action = _find_action(page)

            if action == "submit":
                print("\n=== READY TO SUBMIT ===")
                _safe_print_json("Final values to submit", values.model_dump())
                permission = input("Type YES to submit the application now: ").strip().upper()
                if permission != "YES":
                    print("Submission cancelled.")
                    break
                if _click_action(page, "submit"):
                    submitted = True
                    try:
                        page.wait_for_load_state("networkidle", timeout=25000)
                    except PlaywrightTimeoutError:
                        pass
                    break
                else:
                    print("Submit button not clickable. Stopping.")
                    break

            if action == "next":
                if _click_action(page, "next"):
                    try:
                        page.wait_for_load_state("networkidle", timeout=25000)
                    except PlaywrightTimeoutError:
                        pass
                    continue
                print("Next button not clickable. Stopping.")
                break

            print("No Next/Submit found. Waiting briefly...")
            try:
                page.wait_for_timeout(1500)
            except PlaywrightError:
                pass
            if not _find_action(page):
                break

        if submitted:
            try:
                page.wait_for_timeout(1500)
            except PlaywrightError:
                pass
            print("\n=== SUBMISSION ATTEMPTED ===")
            print(f"Final URL: {page.url}")
            ok, reasons = _submission_success_signal(page)
            print(f"Heuristic: {'success likely' if ok else 'NOT confirmed'}. Signals: {', '.join(reasons)}")
            if args.keep_open or args.headed:
                try:
                    page.bring_to_front()
                except Exception:
                    pass
                input("Press Enter to close browser...")
            browser.close()
            return 0

        print("\n=== NOT SUBMITTED ===")
        print(f"Final URL: {page.url}")
        browser.close()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
