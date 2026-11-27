import type { ConfigIssue } from './api/runs';

export type IssuePathSegment = string | number;

// 'datasets[0].preprocessing[1].BandpassFilter.l_freq' ->
// ['datasets', 0, 'preprocessing', 1, 'BandpassFilter', 'l_freq']
export function parseIssuePath(path: string): IssuePathSegment[] {
  const segments: IssuePathSegment[] = [];
  for (const match of path.matchAll(/([^.[\]]+)|\[(\d+)\]/g)) {
    segments.push(match[2] !== undefined ? Number(match[2]) : match[1]);
  }
  return segments;
}

// The issues one editor shows: on the thing as a whole, and on each of its
// parameters by name.
export interface IssueTargets {
  general: ConfigIssue[];
  byParam: Record<string, ConfigIssue[]>;
}

export const NO_ISSUES: IssueTargets = { general: [], byParam: {} };

export function issueTargets(located: { issue: ConfigIssue; param: string | null }[]): IssueTargets {
  if (located.length === 0) return NO_ISSUES;
  const targets: IssueTargets = { general: [], byParam: {} };
  for (const { issue, param } of located) {
    if (param === null) targets.general.push(issue);
    else (targets.byParam[param] ??= []).push(issue);
  }
  return targets;
}

export function hasErrors(issues: ConfigIssue[]): boolean {
  return issues.some((issue) => issue.severity === 'error');
}
