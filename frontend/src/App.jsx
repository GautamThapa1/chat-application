import { useEffect } from "react";
import { DEFAULT_TITLE } from "./chatStore.js";
import { useStore } from "./StoreContext.js";
import AdminPanel from "./components/AdminPanel.jsx";
import AuthScreen from "./components/AuthScreen.jsx";
import Composer from "./components/Composer.jsx";
import ConfirmDialog from "./components/ConfirmDialog.jsx";
import DocumentsPanel from "./components/DocumentsPanel.jsx";
import FileDrop from "./components/FileDrop.jsx";
import Icon from "./components/Icon.jsx";
import LoadingScreen from "./components/LoadingScreen.jsx";
import PassageDialog from "./components/PassageDialog.jsx";
import PasswordPanel from "./components/PasswordPanel.jsx";
import PdfViewer from "./components/PdfViewer.jsx";
import Sidebar from "./components/Sidebar.jsx";
import Thread from "./components/Thread.jsx";

function ChatApp() {
  const { state, actions } = useStore();
  const listed = state.conversations.find((c) => c.conversation_id === state.activeConversationId);

  const documentsShown = state.documents.open && !state.admin.open && !state.password.open;

  // A chat opened from search may be older than the loaded list.
  const title = listed?.title || state.chats.get(state.activeConversationId)?.conversation?.title;

  useEffect(() => {
    document.title = title ? `${title} · Luma` : "Luma Chat";
  }, [title]);

  useEffect(() => {
    if (!state.sidebarOpen) return undefined;
    const onKeyDown = (event) => {
      if (event.key === "Escape") actions.closeSidebar();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [state.sidebarOpen, actions]);

  return (
    <div id="chat" className={`app${state.sidebarOpen ? " sidebar-open" : ""}`}>
      <div id="scrim" className="scrim" onClick={actions.closeSidebar} />
      <Sidebar />
      <section className="chat">
        <header className="topbar">
          <button id="menu" className="icon-button" type="button" aria-label="Open conversations" onClick={actions.openSidebar}>
            <Icon name="menu" />
          </button>
          <h1 id="chat-title">{state.admin.open ? "Usage" : state.password.open ? "Change password" : documentsShown ? "Documents" : title || DEFAULT_TITLE}</h1>
          {documentsShown && (
            <button type="button" className="icon-button topbar-close" title="Close" aria-label="Close documents"
              onClick={actions.startNewChat}>
              <Icon name="failed" />
            </button>
          )}
        </header>
        {state.admin.open ? <AdminPanel />
          : state.password.open ? <PasswordPanel />
            : documentsShown ? <DocumentsPanel /> : <><Thread /><Composer /></>}
        <FileDrop />
      </section>
      {state.documents.passage && <PassageDialog />}
      {state.documents.viewer && <PdfViewer />}
      {state.confirm && <ConfirmDialog />}
    </div>
  );
}

export default function App() {
  const { state } = useStore();
  if (state.view === "auth") return <AuthScreen />;
  if (state.view === "chat") return <ChatApp />;
  return <LoadingScreen />;
}
