import { useEffect, useState } from 'react';

import { apiErrorMessage } from '../../shared/api/client';
import { validateRunConfig, type ConfigIssue, type RunKind } from '../../shared/api/runs';

// 'idle': nothing to check yet (no config, or it doesn't compile).
// 'unavailable': the check itself failed (no worker answered) - the run can
// still be started, the worker validates it again before running.
export type ConfigValidationStatus = 'idle' | 'checking' | 'valid' | 'invalid' | 'unavailable';

export interface ConfigValidation {
  status: ConfigValidationStatus;
  // The last answer's issues - kept while the next check runs, so the
  // markers don't flicker on every keystroke.
  issues: ConfigIssue[];
  errorCount: number;
  warningCount: number;
  // Why the check is unavailable.
  message: string;
}

const IDLE: ConfigValidation = { status: 'idle', issues: [], errorCount: 0, warningCount: 0, message: '' };

// Validates a run config with the engine while it is being edited: once it
// has stopped changing for `debounceMs`, and only the latest config's answer
// is ever shown.
export function useConfigValidation(kind: RunKind, config: Record<string, unknown> | null, debounceMs: number = 600): ConfigValidation {
  const [validation, setValidation] = useState<ConfigValidation>(IDLE);
  // Compared by content: callers rebuild the config object on every render.
  const configKey: string | null = config === null ? null : JSON.stringify(config);

  useEffect(() => {
    if (configKey === null) {
      setValidation(IDLE);
      return;
    }
    setValidation((previous) => ({ ...previous, status: 'checking' }));
    const controller = new AbortController();
    const timer = setTimeout(() => {
      validateRunConfig(kind, JSON.parse(configKey) as Record<string, unknown>, controller.signal)
        .then((report) => {
          const errorCount = report.issues.filter((issue) => issue.severity === 'error').length;
          setValidation({
            status: report.ok ? 'valid' : 'invalid',
            issues: report.issues,
            errorCount,
            warningCount: report.issues.length - errorCount,
            message: '',
          });
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return;
          setValidation({ ...IDLE, status: 'unavailable', message: apiErrorMessage(err, 'Could not check the configuration.') });
        });
    }, debounceMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [kind, configKey, debounceMs]);

  return validation;
}
