import { useState } from 'react';

import type { ConfigIssue } from '../../shared/api/runs';
import type { ConfigValidation } from './useConfigValidation';

interface ValidationStatusProps {
  validation: ConfigValidation;
  // Takes the user to where an issue is (selects its node, opens its card).
  onSelectIssue?: (issue: ConfigIssue) => void;
}

function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? '' : 's'}`;
}

function summary(validation: ConfigValidation): string {
  const warnings = validation.warningCount > 0 ? ` · ${plural(validation.warningCount, 'warning')}` : '';
  switch (validation.status) {
    case 'checking':
      return validation.issues.length > 0 ? `Checking... (${plural(validation.issues.length, 'issue')})` : 'Checking...';
    case 'valid':
      return `Valid${warnings}`;
    case 'invalid':
      return `${plural(validation.errorCount, 'error')}${warnings}`;
    case 'unavailable':
      return 'Not checked';
    default:
      return '';
  }
}

// The engine's verdict on the config being edited, next to the Run/Train
// button. Opens the list of issues, each linking to where it is.
export function ValidationStatus({ validation, onSelectIssue }: ValidationStatusProps): JSX.Element | null {
  const [open, setOpen] = useState<boolean>(false);
  if (validation.status === 'idle') return null;

  const hasList = validation.issues.length > 0;
  return (
    <div className="validation-status">
      <button
        type="button"
        className={`validation-status__chip validation-status__chip--${validation.status}`}
        title={validation.status === 'unavailable' ? `${validation.message} The worker checks it again before running.` : undefined}
        disabled={!hasList}
        onClick={() => setOpen((previous) => !previous)}
      >
        <span className="validation-status__dot" aria-hidden="true" />
        {summary(validation)}
      </button>
      {open && hasList && (
        <>
          <div className="validation-status__overlay" onClick={() => setOpen(false)} />
          <ul className="validation-status__list">
            {validation.issues.map((issue) => (
              <li key={`${issue.path}|${issue.code}|${issue.message}`}>
                <button
                  type="button"
                  className={`validation-status__issue validation-status__issue--${issue.severity}`}
                  onClick={() => {
                    setOpen(false);
                    onSelectIssue?.(issue);
                  }}
                >
                  <span className="validation-status__message">{issue.message}</span>
                  {issue.path && <code className="validation-status__path">{issue.path}</code>}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}
