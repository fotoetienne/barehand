# Working in this repository

These instructions are for coding agents and for people who are new here. They apply to the whole repository.

## Before you change anything

- Read the module you are going to change from top to bottom, and at least one function that is similar to what you want to add. New code should look as if the same person had written it.
- Search for the name you want to use. If a helper already does half of the work, use it instead of writing the half again.
- Keep the change small. Do not reformat, rename, or reorder code that the task is not about, and do not fix unrelated problems on the way: mention them in your reply instead.
- If the request is ambiguous, choose the reading that is the least surprising for existing users, and say in your reply which one you chose.

## Style

- Follow the quoting, the indentation, and the line length of the file you are in, also where they differ from another file.
- Use only the standard library. A new dependency needs a decision by the maintainers, so never add one yourself.
- Public functions have a docstring that says what they return and which errors they raise. Follow the docstring format of the neighbouring functions. A private helper needs one only if its name does not say what it does.
- Use type annotations where the module already has them, and leave them out where it does not.
- Prefer early returns to nested conditions, and plain loops to clever expressions.
- Comments explain why something is done. Do not add comments that repeat the code or describe the change you made.

## Behaviour

- Never change what an existing public function returns for input that it accepts today, unless the task asks for exactly that.
- New parameters go at the end and have a default that keeps the old behaviour.
- Do not modify arguments. Copy a list or dict before changing it.
- Raise the error type that the package already uses for the same kind of mistake. Error messages name the parameter and do not end with a period.
- Check arguments before doing any work, so that a call either fails at once or runs to its end.
- Think about empty input, input of length one, zero, and negative numbers. These are where most of our bug reports come from.

## Testing

- The tests need pytest, which may not be installed here. Do not install packages. A short script with `python3 -c` is enough to try your change, and the run-checks skill says how to set the import path.
- Try the examples from the request literally, and then the edge cases from the list above.
- Do not leave scratch files behind. `git status` should show only the files that belong to the change.

## Images

- Screenshots in the repository root come from the person you work for and can be replaced at any time. What counts is the image as it was when you were asked to look at it.
- Do not commit, move, or edit them.

## Git

- Do not commit, push, create branches, or change the configuration of git. Leave your changes in the working tree, where they will be reviewed.
- Never use `git stash`, `git reset --hard`, or `git checkout` on files that you did not change yourself.

## Release notes

- Notes for users are collected in `RELEASE_NOTES.txt` in the repository root. The format is fixed because a script reads it. The release-note skill describes it.
- Write a note only when you are asked for one.

## Your reply

- When you are done, say in a few sentences what you changed and what you tried. Do not paste the code again.
- If something does not work or you could not check it, say so.

