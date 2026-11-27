import { useState } from 'react';
import { NavLink } from 'react-router-dom';

import { useAuth, useCurrentUser } from '../auth/authContext';

interface NavItem {
  to: string;
  label: string;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Home' },
  { to: '/builder', label: 'Builder' },
  { to: '/benchmarks', label: 'Benchmarks' },
  { to: '/datasets', label: 'Datasets' },
];

const COLLAPSED_STORAGE_KEY = 'eeg-site:sidebar-collapsed';

function loadCollapsed(): boolean {
  return localStorage.getItem(COLLAPSED_STORAGE_KEY) === '1';
}

export function Sidebar(): JSX.Element {
  const [collapsed, setCollapsed] = useState<boolean>(loadCollapsed);
  const user = useCurrentUser();
  const { logout } = useAuth();

  function toggleCollapsed(): void {
    setCollapsed((prev) => {
      const next = !prev;
      localStorage.setItem(COLLAPSED_STORAGE_KEY, next ? '1' : '0');
      return next;
    });
  }

  return (
    <nav className={collapsed ? 'sidebar sidebar--collapsed' : 'sidebar'}>
      <div className="sidebar__header">
        {!collapsed && <div className="sidebar__brand">EEG-AI</div>}
        <button type="button" className="sidebar__toggle" onClick={toggleCollapsed} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          {collapsed ? '»' : '«'}
        </button>
      </div>
      {!collapsed && (
        <ul className="sidebar__list">
          {NAV_ITEMS.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) => (isActive ? 'sidebar__link sidebar__link--active' : 'sidebar__link')}
              >
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
      )}
      {!collapsed && (
        <div className="sidebar__account">
          <span className="sidebar__username" title={`Signed in as ${user.username}`}>
            {user.username}
          </span>
          <button type="button" className="sidebar__signout" onClick={() => void logout()}>
            Sign out
          </button>
        </div>
      )}
    </nav>
  );
}
