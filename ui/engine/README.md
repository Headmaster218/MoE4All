# Shared Engine UI

Open `index.html`, or double-click `Preview-Engine-UI.cmd` at the repository root.
There is no dependency installation or frontend compilation step.

The task flow, public defaults, model catalog and advanced field definitions follow
the existing Windows wizard. `schema.js` is a source snapshot exported using
`scripts/export-engine-ui-schema.ps1`; the exporter reads only defaults and the
pure catalog function, never saved user settings or the full launch script.

One set of HTML/CSS/JavaScript covers desktop, narrow portrait/cover screens,
landscape and tablet widths. Preview controls can simulate a phone/tablet,
rotation and an on-screen keyboard. Real hosts supply their measured viewport
and keyboard visibility. The conversation, page body and modal body scroll
independently; input and action areas stay outside those scroll regions.

## Preview boundary

`host.js` uses a clearly marked, local demonstration adapter when opened as a
local file or with the explicit `?preview=1` option and no native host is supplied.
A normal hosted origin without a native bridge fails visibly rather than
silently simulating a real engine. Model loading, output, timing rows, downloads, authorization and
submission receipts are simulated. No inference process, model download,
GitHub PR or Cloudflare upload is started. Preview data is not an `.m4b` or
`.m4e` report and must not enter the benchmark database. Browser preferences
use the isolated `moe4all.engine.shared-ui.preview.v1` namespace. API keys are
excluded from saved/exported settings.

Android packaging serves these canonical assets with the native adapter from
`android/app/src/main/assets/android-host.js`. It uses real JNI inference,
SAF file handles, module services, downloads and compressed reports.
The browser preview remains isolated from that runtime. The Windows launcher
and legacy CMD/SH entries are not replaced by this frontend.

## Native host boundary

Before loading `host.js`, a shell provides `window.EngineNativeHost`:

```js
{
  preview: false,
  request(command, payload) { /* Promise<result>; reject actionable failures */ },
  subscribe(listener) { /* return unsubscribe; events described below */ }
}
```

The shared UI owns task navigation, configuration forms, consent dialogs and
rendering. The native shell owns actual file/directory handles, permission and
URI lifetimes, engine/task lifecycle, state persistence, report packing,
submission recovery, background execution and OTA. It keeps the existing
engine's configuration and report rules; UI consent is never inferred from
a saved preference. Unsupported features must be reported by the host rather
than silently using the demo adapter.

Core requests: `bootstrap`, `save`, `pick_file`, `pick_directory`, `start`,
`stop`, `chat`, `chat_cancel`, `benchmark`, `cancel`, `download`,
`download_pause`, `download_resume`, `download_cancel`, `submit`,
`open_report_directory`, `update`, `install_update`, `reminder_response`.

Events: `state` (phase/progress/rows/requests/logs/download), `chat`
(streamed content/reasoning/timings), `chat_cancelled`, `benchmark_complete`
(original report reference), `keyboard`, `onboarding`, `error`.

File handles are host references, not browser-readable paths. Binary model
data and report contents do not pass through routine UI status events.
Each real backend adapter needs its own integration/runtime validation;
the browser checks validate only this frontend.

Android's optional `network_info` request supplies current Wi-Fi/Ethernet IPv4
addresses for the API page. Local/LAN selection updates the existing listen
address, rather than introducing another engine setting. LAN requires an API
key. Hosts can declare `supportsChatImages: false`; Android currently accepts
images through the chat-completions API rather than the direct chat composer.
