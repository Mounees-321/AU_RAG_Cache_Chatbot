// Student calculators. All arithmetic happens in the browser, never in the LLM.
(() => {
  const $ = (id) => document.getElementById(id);
  const GRADES = { O: 10, "A+": 9, A: 8, "B+": 7, B: 6, C: 5 };

  function attendance(attended, held, required) {
    const percent = (100 * attended) / held;
    const plural = (n) => `${n} ${n === 1 ? "class" : "classes"}`;
    if (100 * attended >= required * held) {
      const canMiss = Math.floor((100 * attended - required * held) / required);
      return `${percent.toFixed(1)}%. ` + (canMiss
        ? `You can miss the next ${plural(canMiss)} and stay at ${required}%.`
        : `Missing the next class takes you below ${required}%.`);
    }
    if (required === 100) return `${percent.toFixed(1)}%. 100% is no longer possible.`;
    const need = Math.ceil((required * held - 100 * attended) / (100 - required));
    return `${percent.toFixed(1)}%. Attend the next ${plural(need)} in a row to reach ${required}%.`;
  }

  function weightedAverage(rows) {
    const credits = rows.reduce((sum, r) => sum + r.credits, 0);
    return credits ? rows.reduce((sum, r) => sum + r.credits * r.points, 0) / credits : null;
  }

  function updateAttendance() {
    const [attended, held, required] = ["attended", "held", "required"].map((id) => $(id).valueAsNumber);
    let text = "Enter the classes you attended and the classes held.";
    if (attended > held) text = "Attended can't be more than classes held.";
    else if (attended >= 0 && held > 0 && required >= 1 && required <= 100) text = attendance(attended, held, required);
    $("attendance-result").textContent = text;
  }

  function field(label, control) {
    const wrapper = document.createElement("label");
    wrapper.append(label, control);
    return wrapper;
  }

  function numberInput(max, step) {
    const input = document.createElement("input");
    Object.assign(input, { type: "number", min: 0, max, step, inputMode: "decimal" });
    return input;
  }

  function addRow(container, controls, update) {
    const row = document.createElement("div");
    row.className = "fields";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.onclick = () => { row.remove(); update(); };
    row.append(...controls, remove);
    container.append(row);
  }

  // Each row's first control holds credits, the second the grade or GPA
  function readRows(container, maxPoints) {
    return [...container.children]
      .map((row) => [...row.querySelectorAll("input, select")].map((c) => parseFloat(c.value)))
      .filter(([credits, points]) => credits > 0 && points >= 0 && points <= maxPoints)
      .map(([credits, points]) => ({ credits, points }));
  }

  function updateGpa() {
    const rows = readRows($("courses"), 10);
    const gpa = weightedAverage(rows);
    $("gpa-result").textContent = gpa === null
      ? "Enter each course's credits and grade."
      : `GPA ${gpa.toFixed(2)} over ${rows.reduce((s, r) => s + r.credits, 0)} credits`;
  }

  function updateCgpa() {
    const cgpa = weightedAverage(readRows($("semesters"), 10));
    $("cgpa-result").textContent = cgpa === null
      ? "Enter each semester's GPA and credits earned."
      : `CGPA ${cgpa.toFixed(2)}`;
  }

  function addCourse() {
    const grade = document.createElement("select");
    grade.add(new Option("Choose", ""));
    for (const [name, points] of Object.entries(GRADES)) grade.add(new Option(name, points));
    addRow($("courses"), [field("Credits", numberInput(20, 0.5)), field("Grade", grade)], updateGpa);
  }

  function addSemester() {
    addRow($("semesters"), [field("Credits", numberInput(60, 0.5)), field("GPA", numberInput(10, 0.01))], updateCgpa);
  }

  for (let i = 0; i < 3; i++) addCourse();
  for (let i = 0; i < 2; i++) addSemester();
  $("add-course").onclick = addCourse;
  $("add-semester").onclick = addSemester;
  $("courses").oninput = updateGpa;
  $("semesters").oninput = updateCgpa;
  for (const id of ["attended", "held", "required"]) $(id).oninput = updateAttendance;
  $("open-tools").onclick = () => $("tools").showModal();
  $("close-tools").onclick = () => $("tools").close();
})();
