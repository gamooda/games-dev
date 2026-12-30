const RELEASES_URL = "https://github.com/gamooda/games-dev/releases";
const STORAGE_KEY = "frostfall-web-worlds-v1";
const screenRoot = document.getElementById("screen");
const dialogRoot = document.getElementById("dialog-root");
let worlds = loadWorlds();
let screen = "main";
let pendingName = "";
let pendingCode = "";
let editingCode = "";
let settings = {
    sensitivity: 0.12,
    volume: 0.55,
    snow: 0.75,
    distance: 95,
    fov: 82
};

function loadWorlds() {
    try {
        const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
        return Array.isArray(value) ? value.filter(item => item && typeof item.code === "string" && typeof item.name === "string") : [];
    } catch {
        return [];
    }
}

function saveWorlds() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(worlds));
}

function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[character]);
}

function makeWorldCode() {
    const bytes = new Uint32Array(1);
    if (window.crypto && crypto.getRandomValues) crypto.getRandomValues(bytes);
    else bytes[0] = Math.floor(Math.random() * 0xffffffff);
    return "FROST-" + bytes[0].toString(16).toUpperCase().padStart(8, "0");
}

function formatDate(timestamp) {
    return new Date(timestamp * 1000).toLocaleDateString("ru-RU", {
        day: "2-digit",
        month: "2-digit",
        year: "numeric"
    });
}

function panel(title, subtitle, content, size = "") {
    return `<section class="panel ${size}">
        <h1 class="panel-title ${title.length > 16 ? "small" : ""}">${title}</h1>
        ${subtitle ? `<p class="panel-subtitle">${subtitle}</p>` : ""}
        <div class="panel-content">${content}</div>
    </section>`;
}

function button(label, action, extra = "") {
    return `<button class="button ${extra}" data-action="${action}" type="button">${label}</button>`;
}

function renderMain() {
    screenRoot.innerHTML = panel("FROSTFALL", "БЕСКОНЕЧНЫЙ СНЕЖНЫЙ МИР", `
        <div class="stack">
            ${button("НОВАЯ ИГРА", "worlds", "full large")}
            ${button("НАСТРОЙКИ", "settings", "full")}
            ${button("ВЫХОД", "quit", "full")}
            <div class="micro" style="margin-top:5px">FROSTFALL • PROCEDURAL WORLD</div>
        </div>`);
}

function renderWorlds() {
    const content = worlds.length ? `
        <div class="world-list">
            ${worlds.map(world => `
                <article class="world-card">
                    <div class="world-preview"><span>FROSTFALL</span></div>
                    <div class="world-info">
                        <h2 class="world-name">${escapeHtml(world.name)}</h2>
                        <div class="world-meta">КОД: ${escapeHtml(world.code)}</div>
                        <div class="world-meta">СОЗДАН: ${formatDate(world.createdAt || Math.floor(Date.now() / 1000))}</div>
                        <div class="world-actions">
                            ${button("ИГРАТЬ", "play", "small")}
                            ${button("ИЗМЕНИТЬ", "rename", "small")}
                            ${button("КОПИРОВАТЬ КОД", "copy", "small")}
                        </div>
                    </div>
                </article>`).join("")}
        </div>` : `
        <div class="empty-state">
            <strong>СОХРАНЁННЫХ МИРОВ ПОКА НЕТ</strong><br>
            Создайте новый мир, чтобы начать исследование.
        </div>`;
    screenRoot.innerHTML = panel("МИРЫ", "Выберите сохранённый мир или создайте новый", `
        ${content}
        <div class="spacer"></div>
        <div class="button-row">
            ${button("СОЗДАТЬ", "create", "primary")}
            ${button("НАЗАД", "main")}
        </div>`, "wide");
}

function renderCreate() {
    screenRoot.innerHTML = panel("СОЗДАНИЕ МИРА", "", `
        <div>
            <label class="form-label" for="world-name">НАЗВАНИЕ МИРА</label>
            <input class="text-input" id="world-name" maxlength="40" placeholder="Например, Северный предел" autocomplete="off">
            <div class="spacer"></div>
            <div class="form-label">УНИКАЛЬНЫЙ КОД МИРА</div>
            <div class="code-line">
                <span class="code-value" id="new-code">${escapeHtml(pendingCode)}</span>
                ${button("КОПИРОВАТЬ", "copy-new", "small")}
            </div>
            <div class="micro" style="margin-top:6px">Код создаётся один раз и не меняется.</div>
            <div class="spacer"></div>
            <div class="stack">
                ${button("СОЗДАТЬ МИР", "create-world", "full large primary")}
                ${button("ОТМЕНА", "worlds", "full")}
            </div>
        </div>`, "medium");
}

function renderRename() {
    const world = worlds.find(item => item.code === editingCode);
    if (!world) {
        screen = "worlds";
        render();
        return;
    }
    screenRoot.innerHTML = panel("ИЗМЕНИТЬ МИР", "", `
        <div>
            <label class="form-label" for="rename-name">НАЗВАНИЕ МИРА</label>
            <input class="text-input" id="rename-name" maxlength="40" value="${escapeHtml(world.name)}">
            <div class="spacer"></div>
            <div class="form-label">КОД МИРА — НЕИЗМЕНЯЕМЫЙ</div>
            <div class="code-line">
                <span class="code-value">${escapeHtml(world.code)}</span>
                ${button("КОПИРОВАТЬ", "copy-current", "small")}
            </div>
            <div class="spacer"></div>
            <div class="stack">
                ${button("СОХРАНИТЬ НАЗВАНИЕ", "save-rename", "full")}
                ${button("ОТМЕНА", "worlds", "full")}
            </div>
        </div>`, "medium");
}

function settingRow(label, key, min, max, step, decimals) {
    const value = settings[key];
    const shown = Number(value).toFixed(decimals);
    return `<div class="setting">
        <div class="setting-head"><span>${label}</span><span class="setting-value" data-value="${key}">${shown}</span></div>
        <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-setting="${key}" aria-label="${label}">
    </div>`;
}

function renderSettings() {
    screenRoot.innerHTML = panel("НАСТРОЙКИ", "", `
        <div class="settings-note">Демонстрационный интерфейс. Параметры не изменяют игру.</div>
        ${settingRow("ЧУВСТВИТЕЛЬНОСТЬ МЫШИ", "sensitivity", 0.03, 0.35, 0.01, 2)}
        ${settingRow("ГРОМКОСТЬ ЗВУКА", "volume", 0, 1, 0.01, 2)}
        ${settingRow("КАЧЕСТВО СНЕГА", "snow", 0.1, 1, 0.05, 2)}
        ${settingRow("ДАЛЬНОСТЬ ПРОРИСОВКИ", "distance", 35, 150, 1, 0)}
        ${settingRow("ПОЛЕ ЗРЕНИЯ", "fov", 65, 110, 1, 0)}
        <div class="spacer"></div>
        ${button("НАЗАД", "main", "full")}
    `, "medium");
}

function render() {
    if (screen === "main") renderMain();
    else if (screen === "worlds") renderWorlds();
    else if (screen === "create") renderCreate();
    else if (screen === "rename") renderRename();
    else if (screen === "settings") renderSettings();
}

function showDialog(title, message, showDownload = true) {
    dialogRoot.innerHTML = `
        <div class="dialog-backdrop" role="presentation">
            <section class="dialog" role="dialog" aria-modal="true" aria-labelledby="dialog-title">
                <h2 id="dialog-title">${title}</h2>
                <p>${message}</p>
                ${showDownload ? `<a class="install-link" href="${RELEASES_URL}" target="_blank" rel="noopener noreferrer">СКАЧАТЬ ПОСЛЕДНЮЮ ВЕРСИЮ</a>` : ""}
                <button class="button" data-action="dialog-close" type="button">ПОНЯТНО</button>
            </section>
        </div>`;
}

async function copyText(value) {
    try {
        await navigator.clipboard.writeText(value);
    } catch {
        const input = document.createElement("textarea");
        input.value = value;
        input.style.position = "fixed";
        input.style.opacity = "0";
        document.body.appendChild(input);
        input.select();
        document.execCommand("copy");
        input.remove();
    }
    showDialog("СКОПИРОВАНО", "Код мира скопирован в буфер обмена.", false);
}

screenRoot.addEventListener("click", event => {
    const control = event.target.closest("[data-action]");
    if (!control) return;
    const action = control.dataset.action;
    if (action === "worlds") screen = "worlds";
    else if (action === "main") screen = "main";
    else if (action === "settings") screen = "settings";
    else if (action === "create") {
        pendingCode = makeWorldCode();
        screen = "create";
    } else if (action === "create-world") {
        const name = document.getElementById("world-name").value.trim();
        if (!name) {
            document.getElementById("world-name").focus();
            return;
        }
        const now = Math.floor(Date.now() / 1000);
        const world = { name, code: pendingCode, seed: parseInt(pendingCode.slice(-8), 16) >>> 0, createdAt: now };
        worlds.unshift(world);
        saveWorlds();
        screen = "worlds";
        render();
        showDialog("МИР СОЗДАН", `Мир «${escapeHtml(name)}» создан. Чтобы войти в него, установите последнюю версию Frostfall.`);
        return;
    } else if (action === "play") {
        const card = control.closest(".world-card");
        const world = worlds.find(item => item.code === card.querySelector(".world-meta").textContent.replace("КОД: ", ""));
        showDialog("ТРЕБУЕТСЯ УСТАНОВКА", `Чтобы войти в мир «${escapeHtml(world ? world.name : "Frostfall")}», установите последнюю версию игры.`);
        return;
    } else if (action === "rename") {
        const card = control.closest(".world-card");
        editingCode = card.querySelector(".world-meta").textContent.replace("КОД: ", "");
        screen = "rename";
    } else if (action === "copy") {
        const card = control.closest(".world-card");
        const code = card.querySelector(".world-meta").textContent.replace("КОД: ", "");
        copyText(code);
        return;
    } else if (action === "copy-new") {
        copyText(pendingCode);
        return;
    } else if (action === "copy-current") {
        copyText(editingCode);
        return;
    } else if (action === "save-rename") {
        const name = document.getElementById("rename-name").value.trim();
        if (!name) {
            document.getElementById("rename-name").focus();
            return;
        }
        const world = worlds.find(item => item.code === editingCode);
        if (world) world.name = name;
        saveWorlds();
        screen = "worlds";
    } else if (action === "quit") {
        showDialog("FROSTFALL", "Чтобы выйти из веб-версии, закройте эту вкладку.", false);
        return;
    }
    render();
});

screenRoot.addEventListener("input", event => {
    const input = event.target.closest("[data-setting]");
    if (!input) return;
    const key = input.dataset.setting;
    settings[key] = Number(input.value);
    const value = screenRoot.querySelector(`[data-value="${key}"]`);
    if (value) {
        const decimals = key === "distance" || key === "fov" ? 0 : 2;
        value.textContent = settings[key].toFixed(decimals);
    }
});

dialogRoot.addEventListener("click", event => {
    if (event.target.closest('[data-action="dialog-close"]') || event.target.classList.contains("dialog-backdrop")) {
        dialogRoot.innerHTML = "";
    }
});

render();