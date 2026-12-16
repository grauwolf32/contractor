/**
 * The parts every Inbox detail shares: the detail bar with its position and
 * previous / next, the heading block, titled blocks and the "Decision
 * recorded" line.
 */
import { useId, useRef, type RefObject, type ReactNode } from "react";

import { ContextLink } from "../../app/context-navigation";
import { Icon } from "../../app/icon";
import { IconButton, StatusChip, StatusGlyph, type StatusTone } from "../../ui";
import { useFocusRequest } from "./use-focus-request";
import type { InboxData } from "./data";
import type { InboxRow } from "./model";

/** What every detail view needs from the page. */
export interface DetailContext {
  data: InboxData;
  /** The selected item's previous and next rows in the list (J and K). */
  previous: InboxRow | undefined;
  next: InboxRow | undefined;
  /** The decision after the selected one, for the decision bar's Next. */
  nextDecision: InboxRow | undefined;
  /** Selects a row (or nothing); keyboard moves replace the history entry. */
  onSelect: (
    row: InboxRow | undefined,
    options?: { replace?: boolean },
  ) => void;
  /**
   * A decision was recorded on the item with this key and title; the
   * outcome is its label ("Not an issue").
   */
  onDecided: (key: string, outcome: string, title: string) => void;
  /** The item to move focus to once it shows, after a decision. */
  focusKey: string | undefined;
  /** Focus has moved there: the request is used up. */
  onFocused: () => void;
  /** "Decision recorded: …" while it is announced. */
  recorded: string;
}

/** A link to an item's own page; going back returns to this selection. */
export function OpenLink({
  to,
  children,
}: {
  to: string;
  children: ReactNode;
}) {
  return (
    <ContextLink returnLabel="Inbox" to={to} className="inbox-open">
      {children}
      <Icon name="open" size={14} />
    </ContextLink>
  );
}

/**
 * The top bar of the detail pane shows where the item is and
 * its position, the link to its own page, and previous / next.
 */
export function DetailBar({
  where,
  label,
  actions,
  context,
  focus,
}: {
  where: string;
  label: string;
  actions?: ReactNode;
  context: DetailContext;
  /** Move focus here once shown: the item arrived after a decision. */
  focus: boolean;
}) {
  const place = useRef<HTMLParagraphElement>(null);
  useFocusRequest(place, focus, context.onFocused);
  const { previous, next, onSelect } = context;
  return (
    <div className="inbox-detail-bar">
      <p className="inbox-detail-where" ref={place} tabIndex={-1}>
        <strong>{where}</strong> <span>{label}</span>
      </p>
      <div className="inbox-detail-actions">
        {actions}
        <IconButton
          className="inbox-step"
          size="sm"
          label="Previous item"
          aria-keyshortcuts="K"
          icon={<Icon name="chevron-up" size={16} />}
          disabled={previous === undefined}
          onClick={() => onSelect(previous, { replace: true })}
        />
        <IconButton
          className="inbox-step"
          size="sm"
          label="Next item"
          aria-keyshortcuts="J"
          icon={<Icon name="chevron-down" size={16} />}
          disabled={next === undefined}
          onClick={() => onSelect(next, { replace: true })}
        />
      </div>
    </div>
  );
}

/** "Decision recorded: …" after the previous item left the list. */
export function Recorded({ text }: { text: string }) {
  if (text === "") return null;
  // The page-level status region announces it; this copy is for the eye.
  return (
    <p className="inbox-recorded" aria-hidden="true">
      <StatusGlyph tone="success" />
      {text}
    </p>
  );
}

/** Heading block of a detail: state chip, title and a meta line. */
export function Head({
  heading,
  tone,
  state,
  title,
  meta,
}: {
  tone: StatusTone;
  state: string;
  heading?: RefObject<HTMLHeadingElement | null>;
  title: ReactNode;
  meta?: ReactNode;
}) {
  return (
    <header className="inbox-head">
      <StatusChip tone={tone}>{state}</StatusChip>
      <h2
        ref={heading}
        tabIndex={heading ? -1 : undefined}
        className="inbox-title"
      >
        {title}
      </h2>
      {meta === undefined ? null : (
        <div className="inbox-head-meta">{meta}</div>
      )}
    </header>
  );
}

/** A titled part of a detail: "Progress", "Primary cause". */
export function Block({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  const id = useId();
  return (
    <section className="inbox-block" aria-labelledby={id}>
      <h3 id={id} className="inbox-block-title">
        {title}
      </h3>
      {children}
    </section>
  );
}
