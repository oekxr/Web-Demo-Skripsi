"""Satu kolom untuk mencari dan memilih video uji."""

import streamlit as st


PICKER_KEY = "test_video_search"
QUERY_LIMIT = 200

_HTML = """
<label for="video-query">Pilih video uji</label>
<div class="picker-field">
    <span class="picker-search" aria-hidden="true"></span>
    <input id="video-query" type="text" role="combobox" aria-autocomplete="list"
           aria-controls="video-options" aria-expanded="false" autocomplete="off"
           placeholder="Cari judul, kanal, atau ID video">
    <button type="button" class="picker-clear" aria-label="Hapus pencarian" hidden>×</button>
</div>
<div class="picker-menu" hidden>
    <ul id="video-options" role="listbox" aria-label="Hasil pencarian video uji"></ul>
</div>
<p class="picker-status" role="status"></p>
"""

_CSS = """
:host {color: var(--st-text-color, #0f172a); font: inherit;}
label {display: block; margin-bottom: .35rem; font-size: .875rem; font-weight: 500;}
.picker-field {position: relative;}
input {
    box-sizing: border-box; width: 100%; min-height: 42px; font: inherit; font-size: .9rem;
    padding: .55rem 2.25rem .55rem 2.1rem; border: 1px solid #e2e8f0; border-radius: .5rem;
    color: inherit; background: var(--st-secondary-background-color, #f1f5f9);
}
input::placeholder {color: #64748b;}
input:focus-visible, .picker-clear:focus-visible {outline: 2px solid var(--st-primary-color, #dc2626); outline-offset: 1px;}
.picker-search {position: absolute; left: .8rem; top: calc(50% - .42rem); color: #64748b; pointer-events: none;}
.picker-search::before {content: ""; display: block; width: .55rem; height: .55rem; border: 1.5px solid; border-radius: 50%;}
.picker-search::after {content: ""; position: absolute; width: .35rem; height: 1.5px; background: currentColor; transform: rotate(45deg); left: .56rem; top: .63rem;}
.picker-clear {
    position: absolute; inset: 0 .3rem 0 auto; width: 2rem; margin-block: .25rem;
    border: 0; border-radius: .375rem; background: transparent; color: #475569;
    font: inherit; font-size: 1.2rem; line-height: 1; cursor: pointer;
}
.picker-clear:hover {background: #e2e8f0;}
.picker-clear[hidden] {display: none;}
.picker-menu {
    box-sizing: border-box; max-height: 15rem; overflow-y: auto; overscroll-behavior: contain;
    scrollbar-gutter: stable; overflow-anchor: none; margin-top: .25rem;
    border: 1px solid #e2e8f0; border-radius: .5rem; background: var(--st-background-color, #fff);
}
ul {position: relative; list-style: none; margin: 0; padding: 0;}
li {
    position: absolute; inset-inline: .2rem; box-sizing: border-box;
    padding: .35rem .65rem; border-radius: .375rem; font-size: .875rem; line-height: 1.25;
    overflow-wrap: anywhere; cursor: pointer;
}
li:hover, li[data-active="true"] {background: #f1f5f9;}
li[data-picked="true"] {background: #fef2f2; padding-right: 1.85rem;}
.option-title {display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden; font-weight: 600;}
.option-meta {margin-top: .14rem; font: .6875rem / 1.35 "JetBrains Mono", ui-monospace, monospace; color: #475569; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.option-check {position: absolute; right: .65rem; top: .52rem; color: #b91c1c; font-weight: 700;}
.picker-status {margin: .4rem 0 0; color: #475569; font-size: .8125rem;}
@media (max-width: 639px) {input {font-size: 1rem;}}
"""

_JS = """
const states = new WeakMap();
const rowHeight = 64;

export default function ({parentElement, data, setTriggerValue}) {
    const input = parentElement.querySelector("input");
    input.maxLength = data.queryLimit;
    const clear = parentElement.querySelector(".picker-clear");
    const menu = parentElement.querySelector(".picker-menu");
    const list = parentElement.querySelector("ul");
    const status = parentElement.querySelector(".picker-status");
    let state = states.get(input);
    if (!state || state.reset !== data.reset) {
        clearTimeout(state?.timer);
        state = {reset: data.reset, open: false, active: -1, lastQuery: data.query, pages: new Map(), pendingPage: null};
        input.value = data.selectedLabel || data.query;
        states.set(input, state);
    }
    if (data.query !== state.query) {
        state.query = data.query;
        state.pages.clear();
        state.pendingPage = null;
        state.active = -1;
        menu.scrollTop = 0;
    }
    state.pages.set(data.page, data.options);
    if (state.pendingPage === data.page) state.pendingPage = null;

    function queryValue() {
        return Array.from(input.value.trim()).slice(0, data.queryLimit).join("");
    }

    function render() {
        const ready = queryValue() === data.query || input.value === data.selectedLabel;
        menu.hidden = !(ready && state.open && data.total > 0);
        input.setAttribute("aria-expanded", String(!menu.hidden));
        clear.hidden = !input.value;
        status.textContent = ready ? data.status : "Mencari video…";
        renderVisibleOptions();
    }

    function optionAt(index) {
        const page = Math.floor(index / data.pageSize);
        return state.pages.get(page)?.[index % data.pageSize];
    }

    function renderVisibleOptions() {
        input.removeAttribute("aria-activedescendant");
        if (menu.hidden) {
            list.replaceChildren();
            return;
        }
        list.style.height = (data.total * rowHeight) + "px";
        const start = Math.max(0, Math.floor(menu.scrollTop / rowHeight) - 1);
        const end = Math.min(data.total, Math.ceil((menu.scrollTop + menu.clientHeight) / rowHeight) + 1);
        const options = [];
        let neededPage = null;
        for (let index = start; index < end; index++) {
            const row = optionAt(index);
            if (!row) {
                neededPage ??= Math.floor(index / data.pageSize);
                continue;
            }
            const [id, title, channel] = row;
            const option = document.createElement("li");
            const picked = id === data.selectedId;
            option.id = "video-option-" + index;
            option.style.top = (index * rowHeight) + "px";
            option.style.height = rowHeight + "px";
            option.setAttribute("role", "option");
            option.setAttribute("aria-posinset", String(index + 1));
            option.setAttribute("aria-setsize", String(data.total));
            option.setAttribute("aria-selected", String(state.active >= 0 ? index === state.active : picked));
            option.dataset.active = String(index === state.active);
            option.dataset.picked = String(picked);
            const name = document.createElement("div");
            name.className = "option-title";
            name.textContent = title;
            const info = document.createElement("div");
            info.className = "option-meta";
            info.textContent = channel + " · " + id;
            option.append(name, info);
            if (picked) {
                const check = document.createElement("span");
                check.className = "option-check";
                check.setAttribute("aria-hidden", "true");
                check.textContent = "✓";
                option.append(check);
            }
            option.onmousedown = event => event.preventDefault();
            option.onclick = () => select(id, title, channel);
            if (index === state.active) input.setAttribute("aria-activedescendant", option.id);
            options.push(option);
        }
        list.replaceChildren(...options);
        status.textContent = options.length ? data.status : "Memuat video…";
        if (neededPage !== null && state.pendingPage === null) {
            state.pendingPage = neededPage;
            setTriggerValue("choice", {type: "page", value: neededPage, query: data.query, reset: data.reset});
        }
    }

    function select(id, title, channel) {
        clearTimeout(state.timer);
        input.value = title + " · " + channel + " · " + id;
        state.open = false;
        state.active = -1;
        render();
        status.textContent = data.status;
        setTriggerValue("choice", {type: "select", value: id});
    }

    function search() {
        clearTimeout(state.timer);
        const query = queryValue();
        if (query === state.lastQuery && !data.selectedLabel) return;
        state.lastQuery = query;
        setTriggerValue("choice", {type: "search", value: query});
    }

    clear.onmousedown = event => event.preventDefault();
    menu.onscroll = renderVisibleOptions;
    clear.onclick = () => {
        input.focus();
        input.value = "";
        state.open = true;
        state.active = -1;
        render();
        search();
    };
    input.oninput = () => {
        state.open = true;
        state.active = -1;
        render();
        clearTimeout(state.timer);
        state.timer = setTimeout(search, 250);
    };
    input.onfocus = () => {
        state.open = true;
        if (input.value === data.selectedLabel) input.select();
        render();
    };
    input.onclick = () => {
        if (!state.open) {
            state.open = true;
            render();
        }
    };
    input.onblur = () => {
        state.open = false;
        state.active = -1;
        render();
    };
    input.onkeydown = event => {
        if (event.isComposing) return;
        if (event.key === "Escape") {
            state.open = false;
            state.active = -1;
            render();
        }
        if (event.key === "Enter") {
            event.preventDefault();
            const option = menu.hidden ? null : optionAt(state.active);
            if (option) {
                select(...option);
            } else if (input.value !== data.selectedLabel) {
                search();
            }
        }
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            state.open = true;
            const direction = event.key === "ArrowDown" ? 1 : -1;
            state.active = Math.max(0, Math.min(data.total - 1, state.active + direction));
            render();
            if (!menu.hidden) {
                const top = state.active * rowHeight;
                const bottom = top + rowHeight;
                if (top < menu.scrollTop) menu.scrollTop = top;
                else if (bottom > menu.scrollTop + menu.clientHeight) menu.scrollTop = bottom - menu.clientHeight;
                renderVisibleOptions();
            }
        }
    };
    render();
}
"""

show_video_picker = st.components.v2.component("thesis_video_picker", html=_HTML, css=_CSS, js=_JS)
