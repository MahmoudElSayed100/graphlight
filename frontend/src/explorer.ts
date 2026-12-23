import type { Mode, Replays } from "./types";

/** What the page around the app (hero button, terminal) may ask of it. The app fills it in. */
export const explorer = {
  questions: [] as Replays["questions"],
  suggest: (_id: string) => {},
  setMode: (_mode: Mode) => {},
  glide: (_el: Element | null) => {},
};
