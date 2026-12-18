import { DEFAULT_TITLE, groupLabel } from "../chatStore.js";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Notice from "./Notice.jsx";
import Spinner from "./Spinner.jsx";
import LibraryPanel from "./library/LibraryPanel.jsx";
import SectionTabs from "./library/SectionTabs.jsx";

/** The title with every case-insensitive occurrence of `query` in <mark>. */
function Highlight({ text, query }) {
  const needle = query.trim().toLocaleLowerCase();
  if (!needle) return text;
  const haystack = text.toLocaleLowerCase();
  const parts = [];
  let start = 0;
  for (let at = haystack.indexOf(needle); at !== -1; at = haystack.indexOf(needle, start)) {
    if (at > start) parts.push(text.slice(start, at));
    parts.push(<mark key={at}>{text.slice(at, at + needle.length)}</mark>);
    start = at + needle.length;
  }
  if (start < text.length) parts.push(text.slice(start));
  return parts;
}

function ConversationList() {
  const { state, actions } = useStore();

  if (state.searchActive) {
    if (!state.searchResults.length) {
      // While searching or after an error the status line above says so.
      if (state.searchPending || state.searchFailed) return null;
      return <p className="conversation-empty">No matching chats</p>;
    }
    return state.searchResults.map((result) => (
      <button
        key={result.conversation_id}
        type="button"
        className={`conversation-search-result${state.searchPending ? " stale" : ""}`}
        onClick={() => actions.openSearchResult(result.conversation_id)}
      >
        <strong>
          <Highlight text={result.title || DEFAULT_TITLE} query={state.searchQuery} />
        </strong>
      </button>
    ));
  }

  if (!state.conversations.length) {
    if (state.conversationsLoading) {
      return (
        <p className="conversation-empty" role="status">
          <Spinner /> Loading chats…
        </p>
      );
    }
    if (state.listError) return null;
    return <p className="conversation-empty">No chats yet</p>;
  }

  const rows = [];
  let lastGroup = "";
  for (const conversation of state.conversations) {
    const group = groupLabel(conversation.updated_at);
    if (group !== lastGroup) {
      rows.push(<div key={`group-${group}`} className="conversation-group">{group}</div>);
      lastGroup = group;
    }
    const id = conversation.conversation_id;
    const title = conversation.title || DEFAULT_TITLE;
    const active = id === state.activeConversationId;
    rows.push(
      <div key={id} className={`conversation-item${active ? " active" : ""}`}>
        <button
          type="button"
          className="conversation-select"
          title={title}
          aria-current={active ? "page" : undefined}
          onClick={() => actions.selectConversation(id)}
        >
          <span className="conversation-title">{title}</span>
          {/* A spinner marks chats that are still generating in the background. */}
          {state.chats.get(id)?.generation && (
            <Spinner label="Generating a reply" />
          )}
        </button>
        <button
          type="button"
          className="conversation-delete"
          title="Delete chat"
          aria-label={`Delete ${title}`}
          onClick={() => void actions.deleteConversation(id)}
        >
          <Icon name="trash" />
        </button>
      </div>,
    );
  }
  return rows;
}

/** The chat list, its search and New chat: the sidebar's first tab. */
function ChatsPanel() {
  const { state, actions } = useStore();
  return (
    <div id="library-panel" className="chats-panel" role="tabpanel" aria-labelledby="library-tab-chats">
      <button id="new-chat" className="new-chat" type="button" onClick={actions.startNewChat}>
        <Icon name="plus" />
        New chat
      </button>
      <form
        id="conversation-search-form"
        className="conversation-search-form"
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          void actions.searchPastConversations();
        }}
      >
        <input
          id="conversation-search"
          type="search"
          placeholder="Search chat titles"
          aria-label="Search past conversations"
          maxLength={2000}
          autoComplete="off"
          value={state.searchQuery}
          onChange={(e) => actions.setSearchQuery(e.target.value)}
        />
        <button type="submit" className="button secondary">Search</button>
      </form>
      {!state.searchActive && !state.searchQuery.trim() && state.recentSearches.length > 0 && (
        <ul className="recent-searches" aria-label="Recent searches">
          {state.recentSearches.map((query) => (
            <li key={query} className="recent-search">
              <button
                type="button"
                className="recent-search-run"
                title={query}
                onClick={() => void actions.runRecentSearch(query)}
              >
                {query}
              </button>
              <button
                type="button"
                className="recent-search-remove"
                aria-label={`Remove recent search ${query}`}
                title="Remove"
                onClick={() => actions.removeRecentSearch(query)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      <p
        id="conversation-search-status"
        className={state.searchFailed ? "notice error" : undefined}
        role="status"
        aria-live="polite"
      >
        {state.searchPending && <Spinner />}{state.searchStatus}
      </p>
      {state.listError && (
        <div className="sidebar-error">
          <Notice error onRetry={() => void actions.loadConversations()}>{state.listError}</Notice>
        </div>
      )}
      {state.sidebarError && (
        <div className="sidebar-error"><Notice error>{state.sidebarError}</Notice></div>
      )}
      <nav id="conversations" aria-label="Conversations">
        <ConversationList />
      </nav>
      <button
        id="load-more-conversations"
        className="button ghost"
        type="button"
        hidden={state.searchActive || state.conversationOffset >= state.conversationTotalCount}
        disabled={state.conversationsLoading}
        onClick={() => void actions.loadMoreConversations()}
      >
        Show more
      </button>
    </div>
  );
}

export default function Sidebar() {
  const { state, actions } = useStore();
  const { reminders } = state;

  return (
    <aside id="sidebar" className="sidebar" aria-label="Conversation history">
      <div className="sidebar-top">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">✳</div>
          <span>Luma Chat</span>
        </div>
      </div>
      <SectionTabs />
      {state.library.section === "chats" ? <ChatsPanel /> : <LibraryPanel section={state.library.section} />}
      {state.isAdmin && (
        <button id="open-admin" className="button secondary" type="button"
          aria-pressed={state.admin.open} onClick={() => void actions.openAdmin()}>
          Usage
        </button>
      )}
      <button
        id="enable-task-reminders"
        className="button secondary"
        type="button"
        hidden={!reminders.visible}
        disabled={reminders.busy}
        onClick={() => void actions.toggleTaskReminders()}
      >
        {reminders.enabled ? "Disable task reminders" : "Enable task reminders"}
      </button>
      <p id="task-reminder-status" role="status" aria-live="polite">{reminders.status}</p>
      <div className="sidebar-user">
        <div id="user-avatar" className="avatar" aria-hidden="true">
          {(state.username[0] || "?").toUpperCase()}
        </div>
        <div className="user-meta">
          <div id="user-name">{state.username || "Guest"}</div>
          <div id="connection" className={`connection ${state.connection.state}`} role="status">
            {state.connection.label}
          </div>
        </div>
        <button
          id="open-password"
          className="icon-button"
          type="button"
          title="Change password"
          aria-label="Change password"
          onClick={actions.openPassword}
        >
          <Icon name="key" />
        </button>
        <button
          id="logout"
          className="icon-button"
          type="button"
          title="Log out"
          aria-label="Log out"
          onClick={() => void actions.logout()}
        >
          <Icon name="logout" />
        </button>
      </div>
    </aside>
  );
}
