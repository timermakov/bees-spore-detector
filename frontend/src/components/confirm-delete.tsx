import { useState, type ReactNode } from "react";
import { Trash2 } from "lucide-react";

import { buttonVariants } from "@/components/ui/button";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";

type Props = {
  /** Short entity name for the confirmation copy, e.g. "probe Vdel_7". */
  entityLabel: string;
  onConfirm: () => void;
  children?: ReactNode;
};

/** Delete action with an explicit confirmation step. */
export function ConfirmDelete({ entityLabel, onConfirm, children }: Props) {
  const [open, setOpen] = useState(false);
  return (
    <AlertDialog open={open} onOpenChange={setOpen}>
      <AlertDialogTrigger asChild>
        {children ?? (
          <button
            type="button"
            className={buttonVariants({ variant: "ghost", size: "icon" })}
            aria-label={`Delete ${entityLabel}`}
          >
            <Trash2 className="size-4 text-muted-foreground" />
          </button>
        )}
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete {entityLabel}?</AlertDialogTitle>
          <AlertDialogDescription>
            This permanently removes the record. Linked child records are deleted with it.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction
            onClick={() => {
              onConfirm();
              setOpen(false);
            }}
          >
            Delete
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
