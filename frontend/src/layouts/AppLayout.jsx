import { NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const links = [
  ["/dashboard", "Dashboard"],
  ["/upload", "Upload"],
  ["/history", "History"],
  ["/analytics", "Analytics"],
  ["/evaluation", "Model evaluation"],
  ["/profile", "Profile"],
];

export function AppLayout({ children }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  async function onLogout() {
    await logout();
    navigate("/");
  }

  return (
    <div className="min-h-screen md:grid md:grid-cols-[240px_1fr]">
      <aside className="border-b border-stone-200 bg-tide-900 text-stone-100 md:min-h-screen md:border-b-0">
        <div className="px-5 py-5">
          <p className="font-display text-2xl">Oral Screen</p>
          <p className="mt-1 text-xs text-teal-100/80">Screening aid, not a diagnosis</p>
        </div>
        <nav className="flex gap-1 overflow-x-auto px-3 pb-4 md:block md:space-y-1">
          {links.map(([to, label]) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) =>
                `block whitespace-nowrap rounded-lg px-3 py-2 text-sm ${
                  isActive ? "bg-white/15 font-semibold" : "hover:bg-white/10"
                }`
              }
            >
              {label}
            </NavLink>
          ))}
          {user?.role === "admin" ? (
            <NavLink
              to="/admin"
              className={({ isActive }) =>
                `block rounded-lg px-3 py-2 text-sm ${isActive ? "bg-white/15 font-semibold" : "hover:bg-white/10"}`
              }
            >
              Admin
            </NavLink>
          ) : null}
        </nav>
        <div className="hidden px-5 py-4 text-xs text-teal-100/80 md:block">
          <p>{user?.name}</p>
          <p>{user?.email}</p>
          <button type="button" onClick={onLogout} className="mt-3 text-sm font-semibold text-white">
            Log out
          </button>
        </div>
      </aside>
      <div>
        <div className="flex items-center justify-between border-b border-stone-200 bg-white px-4 py-3 md:hidden">
          <span className="text-sm">{user?.name}</span>
          <button type="button" onClick={onLogout} className="text-sm font-semibold text-tide-800">
            Log out
          </button>
        </div>
        <main className="mx-auto max-w-6xl px-4 py-6">{children}</main>
      </div>
    </div>
  );
}
