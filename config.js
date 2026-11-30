/* ============================================================
   HOST SETUP
   This uses the same Supabase project as the phd_games repository.
   Before the first class, run supabase.sql once (SQL Editor) so the
   results table accepts the three new game codes: rnn, gate, mdp.

   SESSIONS: one label per lecture, so each room screen starts empty
   and the three classes never mix. Change a label (for example
   "qip-L21-repeat") to run the same game again with a clean screen.
   Any page also accepts ?session=... to override this for one class.
   ============================================================ */
window.GAME_CONFIG = {
  SUPABASE_URL: "https://bphschorkhgwnjcxzjkc.supabase.co",
  SUPABASE_KEY: "sb_publishable_P3YBd9zZ57yasBvEYLLy5g_JiLW_8mc",
  SESSIONS: { rnn: "qip-L20", gate: "qip-L21", mdp: "qip-L24" },
  SESSION: "default"
};
