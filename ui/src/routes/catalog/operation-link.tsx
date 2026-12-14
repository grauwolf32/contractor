import { Link, useLocation } from "react-router";
import { operationFor } from "../../api/operation-catalog";
import { locationDestination, operationPath } from "./navigation";

export function ServerOperationLink({
  value,
  returnLabel,
  returnPath,
}: {
  value: string;
  returnLabel: string;
  returnPath?: string;
}) {
  const location = useLocation();
  const identity = <code className="ui-mono">{value}</code>;
  if (!operationFor(value)) return identity;
  return (
    <Link
      to={operationPath(value)}
      state={{
        returnTo: locationDestination({
          ...location,
          pathname: returnPath ?? location.pathname,
        }),
        returnLabel,
        returnState: location.state,
      }}
    >
      {identity}
    </Link>
  );
}
