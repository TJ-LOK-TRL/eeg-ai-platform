// Hands a downloaded file to the browser, as if a link to it was clicked.
export function saveFile(blob: Blob, filename: string): void {
  const url: string = URL.createObjectURL(blob);
  const link: HTMLAnchorElement = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  // Revoked once the browser has taken the file: at once, some cancel the download.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
