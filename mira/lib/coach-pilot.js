import { spawn } from "child_process";
import { closeSync, existsSync, openSync } from "fs";
import { resolve } from "path";

let running = null;
let queued = false;

// Solo ejecuta el piloto fijo de CLARA. El cliente no proporciona comandos.
export async function requestCoachPilot() {
  if (running) { queued = true; return { queued: true }; }
  const root = resolve(process.cwd(), "..");
  const isWin = process.platform === "win32";
  const python = resolve(root, isWin ? ".venv/Scripts/python.exe" : ".venv/bin/python");
  const script = resolve(root, "scripts/coach_copa_pilot.py");
  if (!existsSync(python) || !existsSync(script)) throw Error("El motor local de CLARA no está disponible.");
  const out = openSync(resolve(root, "out/copa_20261010/coach_worker.log"), "a");
  const err = openSync(resolve(root, "out/copa_20261010/coach_worker.err"), "a");
  let child;
  try {
    child = spawn(python, [script, "--once"], {
      cwd: root, ...(isWin ? { windowsHide: true } : {}), stdio: ["ignore", out, err],
    });
    running = child;
  } finally { closeSync(out); closeSync(err); }
  const finish = () => {
    if (running !== child) return;
    running = null;
    if (queued) {
      queued = false;
      requestCoachPilot().catch((error) => console.error("Piloto de CLARA:", error.message));
    }
  };
  child.once("exit", finish);
  child.once("error", finish);
  await new Promise((resolve, reject) => { child.once("spawn", resolve); child.once("error", reject); });
  return { queued: false };
}
