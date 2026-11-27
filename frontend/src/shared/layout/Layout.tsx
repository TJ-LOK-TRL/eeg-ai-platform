import { Outlet } from 'react-router-dom';

import { Sidebar } from './Sidebar';

export function Layout(): JSX.Element {
  return (
    <div className="layout">
      <Sidebar />
      <main className="layout__content">
        <Outlet />
      </main>
    </div>
  );
}
