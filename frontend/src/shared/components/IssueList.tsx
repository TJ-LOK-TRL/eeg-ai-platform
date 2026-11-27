import type { ConfigIssue } from '../api/runs';

// The engine's messages for one place in a config (a parameter, a node, a
// card), errors first.
export function IssueList({ issues }: { issues: ConfigIssue[] }): JSX.Element | null {
  if (issues.length === 0) return null;
  const ordered = [...issues].sort((a, b) => (a.severity === b.severity ? 0 : a.severity === 'error' ? -1 : 1));
  return (
    <ul className="issue-list">
      {ordered.map((issue) => (
        <li key={`${issue.path}|${issue.code}|${issue.message}`} className={`issue-list__item issue-list__item--${issue.severity}`}>
          {issue.message}
        </li>
      ))}
    </ul>
  );
}
