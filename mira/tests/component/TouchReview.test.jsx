/**
 * El revisor de toques: dos entradas (teclado en PC, botones en el cel), UNA
 * lógica. Los tests prueban que ambas producen el mismo código y lo mismo que
 * se guarda — si se desincronizan, alguno de estos truena.
 */
import { render, screen, fireEvent, act, waitFor } from "@testing-library/react";
import TouchReview from "@/components/TouchReview";

const TOQUES = {
  version: "0.1", id: "prueba", scouting: "x.json", video_url: "/clara/p.mp4",
  video_offset_s: 300, fps: 30, equipos: { "*": "Kyoto", a: "Osaka" },
  toques: [
    { clave: "30:1", frame: 30, t: 301, track_id: 1, equipo: "*", dorsal: 7, sugerencia_clara: "serve" },
    { clave: "60:2", frame: 60, t: 302.2, track_id: 2, equipo: "a", dorsal: 12, sugerencia_clara: null },
    { clave: "90:None", frame: 90, t: 303, track_id: null, equipo: null, dorsal: null, sugerencia_clara: null },
  ],
};

let posts;
beforeEach(() => {
  posts = [];
  global.fetch = jest.fn(async (url, opts) => {
    if (url === "/clara/toques-sources.json")
      return { ok: true, json: async () => ({ default_id: "prueba",
        sources: [{ id: "prueba", title: "Prueba", toques_url: "/clara/toques-prueba.json" }] }) };
    if (url === "/clara/toques-prueba.json") return { ok: true, json: async () => TOQUES };
    if (String(url).startsWith("/api/save-toques?")) return { ok: true, json: async () => ({ toques: [] }) };
    if (url === "/api/save-toques") {
      posts.push(JSON.parse(opts.body));
      return { ok: true, json: async () => ({ ok: true, n: posts.at(-1).toques.length }) };
    }
    throw new Error(`fetch inesperado ${url}`);
  });
  window.HTMLMediaElement.prototype.play = jest.fn(() => Promise.resolve());
  window.HTMLMediaElement.prototype.pause = jest.fn();
});

const listo = () => { render(<TouchReview />); return screen.findByTestId("codigo-dv"); };
const tecla = (key) => act(() => { fireEvent.keyDown(window, { key }); });

test("arranca en el primer toque con lo que CLARA vio y propone SAQUE", async () => {
  expect((await listo()).textContent).toBe("*07S~~");
});

test("PC: teclear el código DV lo arma y Enter lo guarda", async () => {
  await listo();
  tecla("#");
  expect(screen.getByTestId("codigo-dv").textContent).toBe("*07S~#");
  tecla("Enter");
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0]).toMatchObject(
    { clave: "30:1", estado: "confirmado", fundamento: "S", evaluacion: "#", equipo: "*", dorsal: 7 });
});

test("el compuesto de ovscout2 se aplica: saque # ⇒ la recepción se propone =", async () => {
  await listo();
  tecla("#"); tecla("Enter");
  // pasó al toque 2: el equipo contrario recibe un ace
  await waitFor(() => expect(screen.getByTestId("codigo-dv").textContent).toBe("a12R~="));
});

test("CEL: los botones producen exactamente lo mismo que el teclado", async () => {
  await listo();
  fireEvent.click(screen.getByRole("button", { name: /perfecto/ }));
  expect(screen.getByTestId("codigo-dv").textContent).toBe("*07S~#");
  fireEvent.click(screen.getByRole("button", { name: /confirmar/ }));
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0]).toMatchObject({ fundamento: "S", evaluacion: "#", equipo: "*", dorsal: 7 });
});

test("CEL: el equipo y el dorsal se eligen con un toque cuando CLARA no los supo", async () => {
  await listo();
  tecla("ArrowRight"); tecla("ArrowRight");          // toque 3: sin equipo ni dorsal
  await waitFor(() => expect(screen.getByTestId("codigo-dv").textContent).toMatch(/^\?00/));
  fireEvent.click(screen.getByRole("button", { name: /Osaka/ }));
  fireEvent.click(screen.getByRole("button", { name: "#12" }));
  expect(screen.getByTestId("codigo-dv").textContent).toMatch(/^a12/);
});

test("no fue toque: se guarda como rechazado sin pedir fundamento", async () => {
  await listo();
  fireEvent.click(screen.getByRole("button", { name: /no fue toque/ }));
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0]).toEqual({ clave: "30:1", frame: 30, track_id: 1, estado: "rechazado" });
});

test("sin fundamento no se confirma: no se inventa", async () => {
  await listo();
  tecla("ArrowRight"); tecla("ArrowRight");          // toque 3 tras dos sin confirmar: propone S
  await waitFor(() => expect(screen.getByTestId("codigo-dv")).toBeTruthy());
  // fuerza un borrador sin fundamento no es posible desde la UI: el portón
  // real está en la ruta (save-toques.test.js); aquí se prueba que la
  // evaluación vacía viaja como null, no como "+"
  tecla("Enter");
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0].evaluacion).toBeNull();
});

test("CEL: la zona se toca en la canchita y se guarda", async () => {
  await listo();
  fireEvent.click(screen.getByRole("button", { name: "zona 1" }));
  fireEvent.click(screen.getByRole("button", { name: /confirmar/ }));
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0].zona).toBe(1);
});

test("PC: el dígito después de la calificación es ZONA, no dorsal", async () => {
  // el fundamento viene prellenado: "+4" = calidad + y zona 4
  await listo();
  tecla("+"); tecla("4"); tecla("Enter");
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0]).toMatchObject({ evaluacion: "+", zona: 4, dorsal: 7 });
});

test("PC: el dígito ANTES del fundamento sigue siendo dorsal", async () => {
  await listo();
  tecla("a"); tecla("1"); tecla("2"); tecla("S"); tecla("6"); tecla("Enter");
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(posts[0].toques[0]).toMatchObject({ equipo: "a", dorsal: 12, fundamento: "S", zona: 6 });
});
