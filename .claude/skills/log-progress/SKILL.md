---
name: log-progress
description: Update LOG.md and the "Current phase" line in CLAUDE.md. Use at the end of a work session, or when I say to log progress, wrap up, or that a playbook step is done.
---
1. Find what changed since the last LOG.md entry: git log, git status, and this
   conversation. LOG.md becomes the blog post and report later, so record only
   what really happened, including what failed.
2. Append an entry to the end of LOG.md (create the file if missing; leave old
   entries alone):

   ## YYYY-MM-DD - Step X.Y: <step name>
   - Did: <one line>
   - Learned: <one line, with the number or the bug if there was one>

   If I did not say what I learned and it is not clear from the session, ask me.
3. Update the "Current phase" line in CLAUDE.md with the current step and the
   next task. Move to the next step only if this step's done-check passed;
   otherwise keep the step and say what is left. Change nothing else in
   CLAUDE.md. If the file or the line is missing, tell me instead of creating it.
4. Show me the new entry and the new line. Do not commit unless I ask.
