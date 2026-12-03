# Frontend dependencies

Dependencies are pinned by package-lock.json; no external fonts, paid assets,
models or checkpoint copies are bundled. Retain the dependency license files
when redistributing a built application. Existing Python notices remain unchanged.

| Package family | License | Upstream |
| --- | --- | --- |
| React / React DOM | MIT | https://react.dev/ |
| Vite / plugin-react / Vitest | MIT | https://vite.dev/ |
| TypeScript | Apache-2.0 | https://www.typescriptlang.org/ |
| Tailwind CSS | MIT | https://tailwindcss.com/ |
| React Router | MIT | https://reactrouter.com/ |
| TanStack Query | MIT | https://tanstack.com/query/ |
| Recharts | MIT | https://recharts.org/ |
| Three.js | MIT | https://threejs.org/ |
| React Three Fiber / Drei | MIT | https://r3f.docs.pmnd.rs/ |
| Lucide | ISC | https://lucide.dev/ |
| Playwright | Apache-2.0 | https://playwright.dev/ |

This table covers direct dependency families; installed transitive packages retain
their own notices and licenses. No upstream endorsement is implied.

Final lockfile review also identified MPL-2.0 (Lightning CSS and platform binaries),
CC-BY-4.0 (caniuse-lite data), 0BSD, BSD-3-Clause, BlueOak-1.0.0, and a combined
MIT/ISC/BSD-3-Clause notice among transitive dependencies. Preserve those upstream
notices and review their terms before redistributing dependency binaries or data.
This source candidate obtains unmodified dependencies through npm; node_modules
and compiled bundles are excluded from Git. Installed packages retain their license
texts. webgl-constants1.1.1 omits license metadata, but its installed LICENSE is MIT;
this was checked directly rather than inferred from the package name.
