interface TextModalProps {
  title: string;
  text: string;
  onClose: () => void;
}

// A long text in a modal, scrolling inside it: an error with its traceback,
// a run's YAML, ...
export function TextModal({ title, text, onClose }: TextModalProps): JSX.Element {
  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-panel trace-error-modal" onClick={(event) => event.stopPropagation()}>
        <div className="modal-panel__header">
          <strong>{title}</strong>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>
        <pre className="trace-error-modal__body">{text}</pre>
      </div>
    </div>
  );
}
