import { useStore } from "../StoreContext.js";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";

const PERIODS = [[1, "Today"], [7, "7 days"], [30, "30 days"]];

const dayStart = (date) => new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();

/** "Today", "3 days ago", or a dash for a time that was never recorded. */
function ago(seconds) {
  if (!seconds) return "—";
  const days = Math.round((dayStart(new Date()) - dayStart(new Date(seconds * 1000))) / 86_400_000);
  if (days <= 0) return "Today";
  return days === 1 ? "Yesterday" : `${days} days ago`;
}

/** When a background worker last finished a pass. */
function lastRun(seconds) {
  if (seconds === null) return "off";
  if (!seconds) return "no finished run yet";
  const minutes = Math.floor((Date.now() / 1000 - seconds) / 60);
  if (minutes < 2) return "running";
  if (minutes < 120) return `last ran ${minutes} minutes ago`;
  return `last ran ${Math.floor(minutes / 60)} hours ago`;
}

const joined = (seconds) => new Date(seconds * 1000)
  .toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });

const short = (n) => (n < 1000 ? String(n) : `${Math.round(n / 1000)}k`);

/** Dollars, with enough digits for one message (a third of a cent). */
function money(dollars) {
  if (dollars === null || dollars === undefined) return "—"; // no price known
  if (dollars === 0) return "$0";
  if (dollars < 0.001) return "<$0.001";
  return `$${dollars.toFixed(dollars < 1 ? 3 : 2)}`;
}

/** Who the users are and how much of the AI each used, with Block. Numbers only. */
export default function AdminPanel() {
  const { state, actions } = useStore();
  const { data, days, loading, error } = state.admin;
  const users = data?.users ?? [];
  const withDocuments = data?.documents !== undefined; // null: no answer
  const activeToday = users.filter((user) => ago(user.last_seen) === "Today").length;
  return (
    <div className="admin-panel" aria-busy={loading}>
      <div className="news-chips" role="group" aria-label="Period">
        {PERIODS.map(([value, label]) => (
          <button key={value} type="button" className="news-chip" aria-pressed={days === value}
            onClick={() => void actions.openAdmin(value)}>{label}</button>
        ))}
      </div>
      {state.admin.reset && (
        <div className="admin-reset" role="status">
          <span>
            Temporary password for {state.admin.reset.username}: <code>{state.admin.reset.temporary}</code>.
            It is not shown again.
          </span>
          <button type="button" className="button secondary admin-block" onClick={actions.dismissReset}>Done</button>
        </div>
      )}
      {error && <Notice error onRetry={() => void actions.openAdmin()}>{error}</Notice>}
      {loading && !data && <p role="status"><Spinner /> Loading…</p>}
      {data && (
        <>
          <p className="admin-summary">
            {`${users.length} users · ${activeToday} active today · ${data.calls_today} model call${data.calls_today === 1 ? "" : "s"} today · `
              + (data.daily_limit ? `limit ${data.daily_limit} messages a day` : "no daily limit")}
          </p>
          {data.workers?.length > 0 && (
            <p className="admin-summary admin-workers">
              Background work: {data.workers.map((w) => `${w.name} ${lastRun(w.last_success)}`).join(" · ")}
            </p>
          )}
          {data.documents && (
            <p className="admin-summary">
              {`Document embeddings today: ${data.documents.embeds_today} of ${data.documents.embeds_limit} for indexing, `
                + `${data.documents.questions_today} for questions`}
            </p>
          )}
          {data.cost_usd !== undefined && (
            <p className="admin-summary admin-cost">
              {data.cost_usd === null ? `No price is known for ${data.model}, so no cost is shown.`
                : `Estimated cost: ${money(data.cost_usd)} for this period, at Google's paid price for ${data.model}. `
                  + "The free tier costs nothing. Embeddings and web searches are not included."}
            </p>
          )}
          <div className="table-scroll">
            <table className="admin-table">
              <thead>
                <tr>
                  {["User", "Joined", "Last active", "Messages", "Model calls", "Tokens", "Estimated cost", "Web searches",
                    ...(withDocuments ? ["Documents", "Document embeddings"] : []), "Access"]
                    .map((heading) => <th key={heading} scope="col">{heading}</th>)}
                </tr>
              </thead>
              <tbody>
                {users.map((user) => (
                  <tr key={user.user_id}>
                    <th scope="row">{user.username}</th>
                    <td>{joined(user.created_at)}</td>
                    <td>{ago(user.last_seen)}</td>
                    <td>{user.messages}</td>
                    <td>{user.model_calls}</td>
                    <td>{short(user.tokens_in + user.tokens_out)}</td>
                    <td>{money(user.cost_usd)}</td>
                    <td>{user.web_searches}</td>
                    {withDocuments && <td>{user.documents ?? "—"}</td>}
                    {withDocuments && <td>{user.document_embeds ?? "—"}</td>}
                    <td>
                      {user.admin ? "Admin" : (
                        <>
                          {user.blocked && <span className="admin-blocked">Blocked</span>}
                          <button type="button" className="button secondary admin-block"
                            onClick={() => void actions.setUserBlocked(user.user_id, !user.blocked)}>
                            {user.blocked ? "Unblock" : "Block"}
                          </button>
                          <button type="button" className="button secondary admin-block"
                            onClick={() => void actions.resetPassword(user.user_id, user.username)}>
                            Reset password
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
