/** @jest-environment node */
import { mkdirSync, readFileSync, writeFileSync } from "fs";
import { GET, POST, errorDeRevision, rutaConfirmados } from "@/app/api/save-toques/route";

jest.mock("fs", () => ({ mkdirSync: jest.fn(), readFileSync: jest.fn(), writeFileSync: jest.fn() }));

const valido = { clave: "297:1", frame: 297, estado: "confirmado", fundamento: "S",
                 evaluacion: "+", equipo: "*", dorsal: 7 };
const post = (cuerpo) => POST({ json: async () => cuerpo });

beforeEach(() => { jest.resetAllMocks(); delete process.env.VERCEL; });

test("guarda bajo ../out/toques y nunca fuera", async () => {
  const r = await post({ id: "copa-20261010-piloto", toques: [valido] });
  expect(r.status).toBe(200);
  const ruta = writeFileSync.mock.calls[0][0];
  expect(ruta).toBe(rutaConfirmados("copa-20261010-piloto"));
  expect(ruta.replace(/\\/g, "/")).toMatch(/\/out\/toques\/copa-20261010-piloto\.confirmados\.json$/);
  expect(mkdirSync).toHaveBeenCalled();
});

test("un id con ruta (../) se rechaza: no se escribe fuera de out/", async () => {
  expect((await post({ id: "../../etc", toques: [] })).status).toBe(400);
  expect(writeFileSync).not.toHaveBeenCalled();
});

test("una letra fuera del formato se rechaza ANTES de llegar al .dvw", async () => {
  // el oráculo de Python acepta fundamento Z con 0 issues; el portón es aquí
  const r = await post({ id: "x", toques: [{ ...valido, fundamento: "Z" }] });
  expect(r.status).toBe(400);
  expect(writeFileSync).not.toHaveBeenCalled();
});

test("un toque rechazado no necesita fundamento", () => {
  expect(errorDeRevision({ clave: "1:2", frame: 1, estado: "rechazado" })).toBeNull();
});

test("evaluación vacía es válida: en el .dvw sale ~", () => {
  expect(errorDeRevision({ ...valido, evaluacion: null })).toBeNull();
});

test.each([
  [{ evaluacion: "Q" }, "evaluación"],
  [{ equipo: "x" }, "equipo"],
  [{ dorsal: 100 }, "dorsal"],
  [{ estado: "quizas" }, "estado"],
])("rechaza %p", (cambio, trozo) => {
  expect(errorDeRevision({ ...valido, ...cambio })).toMatch(trozo);
});

test("en Vercel no hay disco: 503", async () => {
  process.env.VERCEL = "1";
  expect((await post({ id: "x", toques: [] })).status).toBe(503);
});

test("GET sin revisión previa devuelve lista vacía, no error", async () => {
  readFileSync.mockImplementation(() => { throw Error("ENOENT"); });
  const r = await GET({ url: "http://localhost/api/save-toques?id=copa" });
  expect(await r.json()).toEqual({ toques: [] });
});

test("zona fuera de 1-9 se rechaza", () => {
  expect(errorDeRevision({ ...valido, zona: 0 })).toMatch("zona");
  expect(errorDeRevision({ ...valido, zona: 10 })).toMatch("zona");
  expect(errorDeRevision({ ...valido, zona: 4 })).toBeNull();
  expect(errorDeRevision({ ...valido, zona: null })).toBeNull();
});
