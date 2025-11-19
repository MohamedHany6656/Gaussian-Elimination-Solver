import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from fractions import Fraction
import copy
import sys
import os

# ---------------------------
# Optional: local image you uploaded (used as icon if present)
# Path from conversation history:
ICON_PATH = "/mnt/data/543b7784-88c9-4e2e-9bed-d8e8cdfa426b.png"
# ---------------------------

# ---------------------------
# Utility: pretty print matrix with big brackets and floats
# ---------------------------
def to_float_str(v):
    if isinstance(v, Fraction):
        return f"{float(v):.6g}"
    return str(v)

def pretty_print_matrix(mat):
    cols = len(mat[0])
    widths = [0] * cols
    for r in mat:
        for j, v in enumerate(r):
            s = to_float_str(v)
            widths[j] = max(widths[j], len(s))
    lines = []
    for r in mat:
        parts = [to_float_str(v).rjust(widths[j]) for j, v in enumerate(r)]
        lines.append("  " + "  ".join(parts))
    if len(lines) == 1:
        return f"⎡{lines[0]} ⎤\n⎣{lines[0]} ⎦"
    top = "⎡" + lines[0] + " ⎤"
    middle = [ "⎢" + ln + " ⎥" for ln in lines[1:-1] ]
    bottom = "⎣" + lines[-1] + " ⎦"
    return "\n".join([top] + middle + [bottom])

# ---------------------------
# Gaussian elimination with ERO steps (uses Fraction for exact arithmetic)
# Returns: status, solution/info, steps_list where each step is (desc, matrix_copy)
# status: 'unique', 'infinite', 'inconsistent'
# ---------------------------
def gaussian_elimination_with_steps(matrix):
    mat = [[Fraction(x) for x in row] for row in matrix]
    steps = []
    steps.append(("Initial matrix", copy.deepcopy(mat)))

    n_rows = len(mat)
    n_cols = len(mat[0])  # augmented => last col is RHS
    row = 0
    pivot_cols = []

    # Forward elimination
    for col in range(n_cols - 1):
        if row >= n_rows:
            break
        # find pivot
        pivot = None
        for r in range(row, n_rows):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != row:
            mat[row], mat[pivot] = mat[pivot], mat[row]
            steps.append((f"Swap R{row+1} <-> R{pivot+1}", copy.deepcopy(mat)))
        # normalize pivot row
        pv = mat[row][col]
        if pv != 1:
            mat[row] = [v / pv for v in mat[row]]
            steps.append((f"R{row+1} = R{row+1} / ({to_float_str(pv)})", copy.deepcopy(mat)))
        # eliminate below
        for r in range(row+1, n_rows):
            if mat[r][col] != 0:
                f = mat[r][col]
                mat[r] = [rv - f * pvv for rv, pvv in zip(mat[r], mat[row])]
                steps.append((f"R{r+1} = R{r+1} - ({to_float_str(f)})*R{row+1}", copy.deepcopy(mat)))
        pivot_cols.append(col)
        row += 1

    # inconsistency check
    for r in range(n_rows):
        if all(mat[r][c] == 0 for c in range(n_cols - 1)) and mat[r][-1] != 0:
            steps.append((f"Inconsistent row R{r+1}", copy.deepcopy(mat)))
            return 'inconsistent', "No solution (inconsistent system)", steps

    # Back substitution (RREF above pivots)
    for i in range(len(pivot_cols) - 1, -1, -1):
        r = i
        col = pivot_cols[i]
        for rr in range(0, r):
            if mat[rr][col] != 0:
                f = mat[rr][col]
                mat[rr] = [v - f * pvv for v, pvv in zip(mat[rr], mat[r])]
                steps.append((f"R{rr+1} = R{rr+1} - ({to_float_str(f)})*R{r+1}", copy.deepcopy(mat)))

    rank = len(pivot_cols)
    n_vars = n_cols - 1
    if rank < n_vars:
        steps.append(("Infinite solutions (rank < variables)", copy.deepcopy(mat)))
        # we return matrix and steps; solution form could be parameterized if needed
        return 'infinite', "Infinite solutions (free variables present)", steps

    # unique solution: each pivot row gives variable
    solution = [Fraction(0)] * n_vars
    for i, c in enumerate(pivot_cols):
        solution[c] = mat[i][-1]
    steps.append(("Unique solution found", copy.deepcopy(mat)))
    return 'unique', solution, steps

# ---------------------------
# Tkinter GUI
# ---------------------------
class GaussGUI:
    def __init__(self, root):
        self.root = root
        root.title("Gaussian Elimination Solver")
        root.configure(bg="#222222")

        # try to set icon if image exists
        try:
            if os.path.exists(ICON_PATH):
                img = tk.PhotoImage(file=ICON_PATH)
                root.iconphoto(False, img)
        except Exception:
            pass

        # top frame (title)
        title = tk.Label(root, text="Enter number of equations:", fg="white",
                         bg="#222222", font=("Segoe UI", 16))
        title.pack(pady=(14, 6))

        # input frame
        inp_frame = tk.Frame(root, bg="#222222")
        inp_frame.pack()

        self.n_entry = tk.Entry(inp_frame, width=10, font=("Consolas", 14), justify="center",
                                bg="#333333", fg="white", insertbackground="white")
        self.n_entry.grid(row=0, column=0, padx=10, pady=6)

        gen_btn = ttk.Button(inp_frame, text="Generate Matrix", command=self.generate_matrix)
        gen_btn.grid(row=0, column=1, padx=12)

        # middle frame for buttons (Solve / Clear)
        mid_frame = tk.Frame(root, bg="#222222")
        mid_frame.pack(pady=18, fill="x")

        self.solve_btn = ttk.Button(mid_frame, text="Solve", command=self.solve, width=16)
        self.solve_btn.pack(side="left", padx=40)

        clear_btn = ttk.Button(mid_frame, text="Clear", command=self.clear_all, width=16)
        clear_btn.pack(side="right", padx=40)

        # matrix frame (will hold dynamic Entry grid)
        self.matrix_container = tk.Frame(root, bg="#222222")
        self.matrix_container.pack(padx=20, pady=6, fill="both")

        # result frame (big text box)
        res_frame = tk.Frame(root, bg="#222222")
        res_frame.pack(padx=20, pady=(8,20), fill="both", expand=True)

        self.result_box = tk.Text(res_frame, bg="#1a1a1a", fg="white", font=("Consolas", 12),
                                  wrap="none")
        self.result_box.pack(side="left", fill="both", expand=True)

        # scrollbars for result
        yscroll = ttk.Scrollbar(res_frame, orient="vertical", command=self.result_box.yview)
        yscroll.pack(side="right", fill="y")
        self.result_box['yscrollcommand'] = yscroll.set

        xscroll = ttk.Scrollbar(root, orient="horizontal", command=self.result_box.xview)
        xscroll.pack(fill="x")
        self.result_box['xscrollcommand'] = xscroll.set

        # store entries and navigation
        self.entry_grid = []  # list of lists of Entry widgets
        self.flat_entries = []  # flattened order for space-navigation

        # binding: if user presses Space while focus on any entry, go to next entry
        root.bind_all("<space>", self.on_space_global, add="+")

    def generate_matrix(self):
        # clear previous
        for w in self.matrix_container.winfo_children():
            w.destroy()
        self.entry_grid.clear()
        self.flat_entries.clear()
        self.result_box.delete("1.0", tk.END)

        n_text = self.n_entry.get().strip()
        if not n_text.isdigit() or int(n_text) <= 0:
            messagebox.showerror("Invalid", "Please enter a positive integer for number of equations.")
            return
        n = int(n_text)
        cols = n + 1  # augmented

        grid_frame = tk.Frame(self.matrix_container, bg="#222222")
        grid_frame.pack(pady=6)

        # create labels for columns (x1 x2 ... | b)
        for j in range(cols):
            if j == cols - 1:
                lbl = tk.Label(grid_frame, text=f" b ", fg="#e0e0e0", bg="#222222", font=("Segoe UI", 11, "bold"))
            else:
                lbl = tk.Label(grid_frame, text=f"x{j+1}", fg="#e0e0e0", bg="#222222", font=("Segoe UI", 11))
            lbl.grid(row=0, column=j, padx=6, pady=4)

        # create entries
        for i in range(n):
            row_entries = []
            for j in range(cols):
                e = tk.Entry(grid_frame, width=8, font=("Consolas", 12), justify="center",
                             bg="#2b2b2b", fg="white", insertbackground="white")
                e.grid(row=i+1, column=j, padx=6, pady=6)
                row_entries.append(e)
                self.flat_entries.append(e)
                # bind Enter to move to next entry (nice addition)
                e.bind("<Return>", self.focus_next)
                # bind BackSpace on empty to move to previous
                e.bind("<KeyPress-BackSpace>", self.backspace_nav)
                # prevent normal space insertion and use it to navigate:
                # we'll handle actual Space press globally (root.bind_all) to move focus.
            self.entry_grid.append(row_entries)

        # set focus to first entry
        if self.flat_entries:
            self.flat_entries[0].focus_set()

    def focus_next(self, event=None):
        # move focus to next widget in flat_entries
        try:
            widget = event.widget
            idx = self.flat_entries.index(widget)
            nxt = self.flat_entries[(idx + 1) % len(self.flat_entries)]
            nxt.focus_set()
        except Exception:
            pass
        return "break"

    def backspace_nav(self, event):
        # if entry is empty, move focus to previous entry
        widget = event.widget
        try:
            if widget.get() == "":
                idx = self.flat_entries.index(widget)
                if idx > 0:
                    prev = self.flat_entries[idx - 1]
                    prev.focus_set()
                    return "break"
        except Exception:
            pass
        # otherwise allow normal backspace
        return None

    def on_space_global(self, event):
        # If focus is on one of our entry widgets, move to next instead of inserting space.
        w = self.root.focus_get()
        if w in self.flat_entries:
            try:
                idx = self.flat_entries.index(w)
                nxt = self.flat_entries[(idx + 1) % len(self.flat_entries)]
                nxt.focus_set()
                return "break"  # prevent default space char
            except Exception:
                return None
        # else allow normal space (e.g., if focus in result box)
        return None

    def read_matrix_from_entries(self):
        if not self.entry_grid:
            messagebox.showwarning("No matrix", "Please generate the matrix first.")
            return None
        matrix = []
        try:
            for row in self.entry_grid:
                row_vals = []
                for e in row:
                    txt = e.get().strip()
                    if txt == "":
                        val = Fraction(0)
                    else:
                        # accept integers, decimals, fractions like 3/4
                        if "/" in txt:
                            val = Fraction(txt)
                        elif "." in txt:
                            val = Fraction(txt)  # Fraction handles string floats
                        else:
                            val = Fraction(int(txt))
                    row_vals.append(val)
                matrix.append(row_vals)
            return matrix
        except Exception as ex:
            messagebox.showerror("Parse error", f"Failed to parse matrix values:\n{ex}")
            return None

    def solve(self):
        matrix = self.read_matrix_from_entries()
        if matrix is None:
            return
        status, result, steps = gaussian_elimination_with_steps(matrix)

        self.result_box.delete("1.0", tk.END)
        for i, (desc, mat) in enumerate(steps):
            self.result_box.insert(tk.END, f"Step {i+1}: {desc}\n")
            self.result_box.insert(tk.END, pretty_print_matrix(mat) + "\n\n")

        self.result_box.insert(tk.END, "=== Final ===\n")
        if status == 'unique':
            sol = result
            for i, v in enumerate(sol):
                self.result_box.insert(tk.END, f"x{i+1} = {to_float_str(v)}\n")
        else:
            self.result_box.insert(tk.END, str(result) + "\n")

    def clear_all(self):
        # clear entries and result
        for w in self.matrix_container.winfo_children():
            w.destroy()
        self.entry_grid.clear()
        self.flat_entries.clear()
        self.result_box.delete("1.0", tk.END)
        self.n_entry.delete(0, tk.END)


# ---------------------------
# Main
# ---------------------------
def main():
    root = tk.Tk()
    # set window size similar to your screenshot
    root.geometry("1200x800")
    gui = GaussGUI(root)
    # slightly style ttk buttons (dark look)
    s = ttk.Style()
    s.theme_use("clam")
    s.configure("TButton", foreground="#ffffff", background="#2b6ea6")
    root.mainloop()

if __name__ == "__main__":
    main()
