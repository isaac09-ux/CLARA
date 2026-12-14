/** @jest-environment node */
import { mkdtempSync, mkdirSync, writeFileSync, rmSync, rmdirSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { readClaraSession } from "@/lib/clara-session";

test("respeta una sesión existente y conserva la vista lateral", () => {
  const s = readClaraSession({ CLARA_CAL_OUT: "cal.json", CLARA_NET_SIDE: "lateral" }, "/missing");
  expect(s.active).toBe(true);
  expect(s.calOut).toBe("cal.json");
  expect(s.netSide).toBe("lateral");
});

test("carga una sesión local válida y rechaza destinos fuera de out", () => {
  const root = mkdtempSync(join(tmpdir(), "mira-coach-session-"));
  const cwd = join(root, "mira");
  mkdirSync(cwd);
  try {
    expect(readClaraSession({}, cwd)).toBeNull();
    writeFileSync(join(cwd, ".clara-session.json"), JSON.stringify({
      calOut: "../out/copa/cal.json", frameUrl: "/clara/copa.jpg", netSide: "lateral",
    }));
    expect(readClaraSession({}, cwd).calOut).toBe(join(root, "out", "copa", "cal.json"));
    writeFileSync(join(cwd, ".clara-session.json"), JSON.stringify({ calOut: "../other.json" }));
    expect(readClaraSession({}, cwd)).toBeNull();
  } finally {
    rmSync(join(cwd, ".clara-session.json"), { force: true });
    rmdirSync(cwd);
    rmdirSync(root);
  }
});
