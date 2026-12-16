import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { useLocation, useSearchParams } from "react-router";

import { useDocumentTitle } from "../../app/document-title";
import { locationDestination } from "../../app/navigation";
import {
  useGuardedNavigate,
  usePageLocationNow,
} from "../../app/page-location";
import { PaneLayout, useListNavigation } from "../../ui";
import { useAnnouncement } from "../decisions/announcement";
import { useInboxData, type InboxData } from "./data";
import { InboxDetail } from "./detail";
import type { DetailContext } from "./detail-parts";
import { InboxList } from "./list";
import {
  distinctCount,
  inboxSubtitle,
  nextToDecide,
  parseRefKey,
  refKey,
  rowIndex,
  type InboxRef,
  type InboxRow,
  type InboxSectionId,
} from "./model";
import { rowPage } from "./present";

import {
  projectQueue,
  readScope,
  scopedSearch,
  type Scope,
} from "./today-model";
import { Back, Today } from "./today";
import "./inbox.css";
import "./today.css";

/** The overview, where focus requests and announcements name no item. */
const OVERVIEW = "";

/** The row the user chose for an item that is listed twice. */
interface RowChoice {
  key: string;
  section: InboxSectionId;
}

/** Whether the lists that could hold this item are still loading. */
function listing(ref: InboxRef, data: InboxData): boolean {
  switch (ref.kind) {
    case "issue":
      return data.pending.decide;
    case "report":
      return data.checks.isPending;
    case "check":
      return data.checks.isPending;
    case "run":
      return false;
  }
}

/**
 * The Inbox at "/" (UUS:26-27): decisions first, then blocked work, finished
 * results and running checks, across every project. The selected item is
 * the `?item=` query, so Back and links restore it; J / K move through the
 * items, Enter opens the item's own page, and C / R / E decide a possible
 * issue in place.
 */
export function InboxRoute() {
  useDocumentTitle("Inbox");
  const source = useInboxData();
  // Selection follows decisions that answer late: only while the user is
  // still on the Inbox.
  const navigate = useGuardedNavigate();
  const location = useLocation();
  const [params] = useSearchParams();
  const scope = readScope(params);
  const data = projectQueue(source, scope);
  const { model } = data;
  const selected = parseRefKey(params.get("item"));
  const selectedKey = selected === undefined ? undefined : refKey(selected);
  // The URL names the item. A check listed twice (stuck and running) is
  // selected in the row the user chose, otherwise in its first row.
  const [choice, setChoice] = useState<RowChoice | undefined>();
  const index =
    selectedKey === undefined
      ? -1
      : rowIndex(
          model.order,
          selectedKey,
          choice?.key === selectedKey ? choice.section : undefined,
        );
  const row = index < 0 ? undefined : model.order[index];
  const position = row?.type === "issue" ? model.reviews.indexOf(row) : -1;

  // Where the page is: the selected item, or the overview.
  const place = selectedKey ?? OVERVIEW;

  // "Decision recorded" outlives the decision bar, which leaves with its
  // item. It shows where it was announced: on the item the decision moved
  // to, or where the user already was when the answer came.
  const { text: announced, announce, clear } = useAnnouncement();
  const [announcedAt, setAnnouncedAt] = useState<string | undefined>();
  // The item (or OVERVIEW) that takes focus once it shows after a decision.
  // The move happens once: opening that item again leaves focus alone.
  const [focusKey, setFocusKey] = useState<string | undefined>();
  const onFocused = useCallback(() => setFocusKey(undefined), []);
  // Any other change of selection (a row, a key, Back, a link) ends both.
  // Adjusted while rendering, as React recommends over an effect: the
  // decision sets them for the place it moves to before the URL follows.
  const [lastPlace, setLastPlace] = useState(place);
  if (lastPlace !== place) {
    setLastPlace(place);
    if (announcedAt !== place) setAnnouncedAt(undefined);
    if (focusKey !== undefined && focusKey !== place) setFocusKey(undefined);
  }
  const recorded = announcedAt === place ? announced : "";

  // A decision's answer can arrive after the user moved on or left the
  // Inbox: pageNow() says where they are when it comes, and these hold the
  // Decide rows the page last showed.
  const pageNow = usePageLocationNow();
  const decideRows = useRef(model.reviews);
  // Where the selected decision sat in Decide: a refresh can remove it
  // before the Server answers, and the item after it moved into its place.
  const decisionPosition = useRef<{ key: string; index: number } | undefined>(
    undefined,
  );
  useLayoutEffect(() => {
    decideRows.current = model.reviews;
    if (selectedKey !== undefined && position >= 0)
      decisionPosition.current = { key: selectedKey, index: position };
  });
  const select = useCallback(
    (
      target: InboxRow | undefined,
      options: { replace?: boolean; focus?: boolean } = {},
    ) => {
      setChoice(
        target === undefined
          ? undefined
          : { key: target.key, section: target.section },
      );
      setFocusKey(
        options.focus === true ? (target?.key ?? OVERVIEW) : undefined,
      );
      void navigate(
        {
          pathname: "/",
          search: scopedSearch(
            readScope(new URLSearchParams(pageNow()?.search)),
            target,
          ),
        },
        { replace: options.replace ?? false },
      );
    },
    [navigate, pageNow],
  );
  // A move by the user: the last decision's message no longer applies.
  const move = useCallback(
    (target: InboxRow | undefined, options: { replace?: boolean } = {}) => {
      clear();
      select(target, options);
    },
    [clear, select],
  );
  // A row the user clicked; its link puts the item in the URL.
  const choose = useCallback(
    (target: InboxRow) => {
      clear();
      setFocusKey(undefined);
      setChoice({ key: target.key, section: target.section });
    },
    [clear],
  );

  const announceAt = useCallback(
    (at: string, text: string) => {
      setAnnouncedAt(at);
      announce(text);
    },
    [announce],
  );
  const onDecided = useCallback(
    (key: string, outcome: string, title: string) => {
      // The user left the Inbox while the decision was on its way (the next
      // page may still be loading, with the Inbox on screen).
      const now = pageNow();
      if (now === undefined) return;
      const item = parseRefKey(new URLSearchParams(now.search).get("item"));
      const current = item === undefined ? undefined : refKey(item);
      if (current !== key) {
        // They moved on in the Inbox: they stay where they are, and the
        // message names what was decided.
        announceAt(
          current ?? OVERVIEW,
          `Decision recorded on “${title}”: ${outcome}.`,
        );
        return;
      }
      const former = decisionPosition.current;
      const next = nextToDecide(
        decideRows.current,
        key,
        former?.key === key ? former.index : undefined,
      );
      announceAt(next?.key ?? OVERVIEW, `Decision recorded: ${outcome}.`);
      select(next, { replace: true, focus: true });
    },
    [announceAt, pageNow, select],
  );

  const { containerProps } = useListNavigation({
    count: model.order.length,
    index,
    onMove: (next) => move(model.order[next], { replace: true }),
    onOpen: (at) => {
      const target = model.order[at];
      if (target === undefined) return;
      void navigate(rowPage(target), {
        state: {
          returnTo: locationDestination(location),
          returnLabel: "Inbox",
          returnState: location.state,
        },
      });
    },
  });

  function change(patch: Partial<Scope>, replace = false) {
    clear();
    setChoice(undefined);
    void navigate(
      { pathname: "/", search: scopedSearch({ ...scope, ...patch }) },
      { replace },
    );
  }
  const filtered = !!(scope.project || scope.query || scope.group);
  const decideCount = filtered
    ? model.decide.length
    : (data.summary.needsDecision ?? model.reviews.length) +
      model.questions.length;
  const settled =
    model.order.length > 0 || !Object.values(data.pending).some(Boolean);
  const subtitle = settled
    ? inboxSubtitle({
        decide: decideCount,
        decideIncomplete:
          data.summary.partial ||
          data.limited.decide ||
          data.unavailable.decide ||
          data.pending.decide,
        limited:
          data.unavailable.unblock ||
          data.unavailable.ready ||
          data.limited.unblock ||
          data.limited.ready,
        unblock: distinctCount(model.unblock),
        ready: distinctCount(model.ready),
        running: model.running.length,
      })
    : "Checking what needs you…";

  const context: DetailContext = {
    data,
    previous: index > 0 ? model.order[index - 1] : undefined,
    next: index < 0 ? undefined : model.order[index + 1],
    nextDecision: position < 0 ? undefined : model.reviews[position + 1],
    onSelect: move,
    onDecided,
    focusKey,
    onFocused,
    recorded,
  };

  // A fragment: the shell lays out a PaneLayout that is the content's child.
  return (
    <>
      <p className="ui-visually-hidden" role="status">
        {recorded}
      </p>
      <PaneLayout
        className="inbox-workspace td"
        listLabel="Inbox"
        detailLabel="Selected item"
        showDetail={selected !== undefined || !scope.queue}
        backLink={
          selected
            ? { to: "/" + scopedSearch(scope), label: "Inbox" }
            : undefined
        }
        list={
          <InboxList
            data={data}
            subtitle={subtitle}
            change={change}
            selected={row}
            onChoose={choose}
            containerProps={containerProps}
          />
        }
        detail={
          selected === undefined ? (
            <Today data={data} context={context} change={change} />
          ) : (
            <>
              <Back scope={scope} />
              <InboxDetail
                selected={selected}
                row={row}
                loading={listing(selected, data)}
                context={context}
              />
            </>
          )
        }
      />
    </>
  );
}
