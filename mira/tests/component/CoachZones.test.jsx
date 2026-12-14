import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import Hud from "@/components/Hud";
import CoachZones from "@/components/CoachZones";

afterEach(() => { delete global.fetch; jest.useRealTimers(); });

test("la revisión no se desmonta al cambiar de pestaña", async () => {
  global.fetch = jest.fn(async (url) => ({
    ok: url !== "/clara/coach-sources.json", json: async () => ({ active: false }),
  }));
  render(<Hud />);
  fireEvent.click(screen.getByRole("button", { name: "Revisar zonas" }));
  const frame = await screen.findByTitle("Revisión de zonas del coach");
  expect(frame).toHaveAttribute("src", "/clara/coach-zones.html");
  fireEvent.click(screen.getByRole("button", { name: "Video / Frames" }));
  expect(frame).not.toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Revisar zonas" }));
  expect(screen.getByTitle("Revisión de zonas del coach")).toBe(frame);
  expect(frame).toBeVisible();
});

test("un partido sin revisión muestra un mensaje útil", async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: false });
  render(<CoachZones />);
  await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Todavía no hay una revisión"));
  expect(screen.queryByTitle("Revisión de zonas del coach")).not.toBeInTheDocument();
});

test("abre la copa por defecto y permite cambiar de partido", async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({
    default_id: "copa", sources: [
      { id: "anterior", title: "Prueba anterior", review_url: "/clara/coach-anterior.html" },
      { id: "copa", title: "Copa del 5 de julio", review_url: "/clara/coach-copa.html" },
      { id: "invalid", title: "Sitio externo", review_url: "https://example.com/review.html" },
    ],
  }) });
  render(<CoachZones />);
  const frame = await screen.findByTitle("Revisión de zonas del coach");
  expect(frame).toHaveAttribute("src", "/clara/coach-copa.html");
  expect(screen.getByLabelText("Partido")).toHaveValue("copa");
  expect(screen.queryByRole("option", { name: "Sitio externo" })).not.toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Partido"), { target: { value: "anterior" } });
  expect(screen.getByTitle("Revisión de zonas del coach")).toHaveAttribute("src", "/clara/coach-anterior.html");
});

test("un video nuevo abre su propio reproductor sin propuestas de otro partido", async () => {
  global.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => ({
    default_id: "copa_octubre", sources: [
      { id: "copa_octubre", title: "Copa · 10 de octubre", video_url: "/clara/copa-20261010.mp4" },
      { id: "anterior", title: "Prueba anterior", review_url: "/clara/coach-anterior.html" },
    ],
  }) });
  render(<CoachZones />);
  expect(await screen.findByLabelText("Video del partido seleccionado"))
    .toHaveAttribute("src", "/clara/copa-20261010.mp4");
  expect(screen.getByRole("status")).toHaveTextContent("todavía no se han generado");
  expect(screen.queryByTitle("Revisión de zonas del coach")).not.toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Partido"), { target: { value: "anterior" } });
  expect(screen.getByTitle("Revisión de zonas del coach")).toHaveAttribute("src", "/clara/coach-anterior.html");
});

test("las propuestas del partido aparecen al terminar el trabajo local", async () => {
  jest.useFakeTimers();
  const before = { default_id: "copa", sources: [
    { id: "copa", title: "Copa", video_url: "/clara/copa.mp4", analysis_status: "analyzing" },
  ] };
  const after = { default_id: "copa", sources: [
    { ...before.sources[0], review_url: "/clara/coach-copa.html", analysis_status: "pilot_ready" },
  ] };
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => before })
    .mockResolvedValue({ ok: true, json: async () => after });
  render(<CoachZones />);
  expect(await screen.findByLabelText("Video del partido seleccionado")).toBeInTheDocument();
  await act(async () => { jest.advanceTimersByTime(5000); });
  expect(screen.getByTitle("Revisión de zonas del coach"))
    .toHaveAttribute("src", "/clara/coach-copa.html");
});

test("un nuevo ajuste recarga la revisión sin seguir mostrando el resultado anterior", async () => {
  jest.useFakeTimers();
  const source = { id: "copa", title: "Copa", review_url: "/clara/coach-copa.html" };
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ sources: [{ ...source, review_revision: "a".repeat(64) }] }) })
    .mockResolvedValue({ ok: true, json: async () => ({ sources: [{ ...source, review_revision: "b".repeat(64) }] }) });
  render(<CoachZones />);
  const previous = await screen.findByTitle("Revisión de zonas del coach");
  expect(previous).toHaveAttribute("src", `/clara/coach-copa.html?v=${"a".repeat(64)}`);
  await act(async () => { jest.advanceTimersByTime(5000); });
  const current = screen.getByTitle("Revisión de zonas del coach");
  expect(current).not.toBe(previous);
  expect(current).toHaveAttribute("src", `/clara/coach-copa.html?v=${"b".repeat(64)}`);
});
