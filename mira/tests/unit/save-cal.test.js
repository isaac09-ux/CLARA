/** @jest-environment node */
import { writeFileSync } from "fs";
import { readClaraSession } from "@/lib/clara-session";
import { requestCoachPilot } from "@/lib/coach-pilot";
import { POST } from "@/app/api/save-cal/route";

jest.mock("fs", () => ({ writeFileSync: jest.fn() }));
jest.mock("@/lib/clara-session", () => ({ readClaraSession: jest.fn() }));
jest.mock("@/lib/coach-pilot", () => ({ requestCoachPilot: jest.fn() }));

beforeEach(() => {
  jest.resetAllMocks();
  readClaraSession.mockReturnValue({ calOut: "cal-test.json", coachPilot: true });
  requestCoachPilot.mockResolvedValue({ queued: false });
});

test("guardar la cancha inicia el piloto solo después de escribir el ajuste", async () => {
  const cal = { frame_shape: [1080, 1920] };
  const response = await POST({ json: async () => cal });
  expect(response.status).toBe(200);
  expect(writeFileSync).toHaveBeenCalledWith("cal-test.json", JSON.stringify(cal, null, 2), "utf-8");
  expect(requestCoachPilot).toHaveBeenCalledTimes(1);
  expect(writeFileSync.mock.invocationCallOrder[0]).toBeLessThan(requestCoachPilot.mock.invocationCallOrder[0]);
});

test("la sesión normal de CLARA guarda sin lanzar el piloto de la copa", async () => {
  readClaraSession.mockReturnValue({ calOut: "cal-test.json", coachPilot: false });
  expect((await POST({ json: async () => ({}) })).status).toBe(200);
  expect(requestCoachPilot).not.toHaveBeenCalled();
});

test("si falla el guardado no se lanza el análisis", async () => {
  writeFileSync.mockImplementation(() => { throw Error("sin espacio"); });
  expect((await POST({ json: async () => ({}) })).status).toBe(500);
  expect(requestCoachPilot).not.toHaveBeenCalled();
});

test("un fallo de inicio informa que la cancha sí quedó guardada", async () => {
  requestCoachPilot.mockRejectedValue(Error("motor no disponible"));
  const response = await POST({ json: async () => ({}) });
  expect(response.status).toBe(503);
  expect((await response.json()).error).toMatch(/se guardó/);
});
