import { Link } from "react-router-dom";

export function PublicLayout({ children }) {
  return (
    <div className="min-h-screen">
      <header className="border-b border-stone-200 bg-paper/90">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4">
          <Link to="/" className="font-display text-xl text-tide-900">
            Oral Screen
          </Link>
          <nav className="flex gap-3 text-sm font-semibold">
            <Link to="/login" className="rounded-lg px-3 py-2 hover:bg-white">
              Log in
            </Link>
            <Link to="/register" className="btn-primary">
              Register
            </Link>
          </nav>
        </div>
      </header>
      <main>{children}</main>
    </div>
  );
}
