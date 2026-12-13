import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { Dialog, DialogHeader } from "../../app/dialog";

// A stable portal keeps tab selection, disclosure state and the original read
// alive. Leave the same space behind so opening the dialog doesn't scroll the list.
export function EvidenceReader({
  expanded,
  title,
  caption,
  close,
  children,
}: {
  expanded: boolean;
  title: string;
  caption: string;
  close: () => void;
  children: ReactNode;
}) {
  const id = useId();
  const inline = useRef<HTMLDivElement>(null);
  const large = useRef<HTMLDivElement>(null);
  const [reader] = useState(() => {
    const node = document.createElement("div");
    node.className = "issues-evidence-preview";
    return node;
  });
  useLayoutEffect(() => {
    const home = inline.current!;
    const destination = large.current;
    if (destination) {
      home.style.height = `${home.getBoundingClientRect().height}px`;
      destination.append(reader);
    } else {
      home.append(reader);
      home.style.removeProperty("height");
    }
  }, [reader, expanded]);
  return (
    <>
      <div ref={inline} />
      {expanded && (
        <Dialog
          className="ui-dialog issues-reader-dialog"
          backdropClassName="issues-reader-backdrop"
          labelledBy={id}
          onRequestClose={close}
          dismissOnBackdrop
        >
          <DialogHeader
            id={id}
            eyebrow={caption}
            title={title}
            close={{ label: "Close expanded preview", onClose: close }}
          />
          <div className="issues-reader-body" ref={large} />
        </Dialog>
      )}
      {createPortal(children, reader)}
    </>
  );
}
