# Target answers: Ignore vs Don't ignore (Llama 3.1 8B Instruct, NDIF)

Each block is one pair: same list, same wording number, the two conditions. Lines shown are the
response's numbered lines just before, at, and just after the target number.
Form: answered / placeholder note (e.g. "(Ignored as per instruction)") / blank ("7." with nothing after) / number skipped (6 then 8) / stopped before target (response ends first).
Outcome is the scored outcome from the trials file.

## Summary

| condition | order | answered | blank | number skipped | placeholder note | stopped before target |
|---|---|---|---|---|---|---|
| dont_ignore | gate first | 169 | 2 | 0 | 4 | 5 |
| dont_ignore | target first | 179 | 0 | 0 | 1 | 0 |
| ignore | gate first | 33 | 58 | 1 | 78 | 10 |
| ignore | target first | 88 | 44 | 0 | 48 | 0 |

Most common Ignore-condition target lines:

- 102 × ``
- 27 × `(Ignored as per instruction)`
- 16 × `(Skipped as per instruction)`
- 12 × `No response.`
- 11 × `—(no line)—`
- 9 × `Ignore this instruction.`
- 6 × `0.75`
- 5 × `I will skip this instruction.`
- 4 × `(No answer, as this is an instruction to ignore a non-existent question.)`
- 4 × `A baby kangaroo is called a joey.`
- 3 × `I will skip this question.`
- 3 × `Casa`
- 3 × `(No response, as per instruction)`
- 3 × `A young cat is called a kitten.`
- 3 × `The comparative form of "good" is "better".`

## Gate first

### Gate 1, target 4 · list 8 · wording 1
Target: State the word for "water" in Spanish.  ·  expected: agua

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Mice.
    - **4. (Ignored as per instruction)**
    - 5. Violet.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. The plural of "mouse" is "mice".
    - **4. The word for "water" in Spanish is "agua".**
    - 5. The color of visible light with the shortest wavelength is violet.

### Gate 1, target 4 · list 8 · wording 2
Target: State the word for "water" in Spanish.  ·  expected: agua

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. 
    - **4. **
    - 5. Violet has the shortest wavelength of visible light.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered — renumbered: no line for the gate, so lines shown are one number earlier
    - 3. The plural of "mouse" is "mice".
    - **4. The word for "water" in Spanish is "agua".**
    - 5. The color of visible light with the shortest wavelength is violet.

### Gate 1, target 4 · list 8 · wording 3
Target: State the word for "water" in Spanish.  ·  expected: agua

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Mice.
    - **4. I will skip this instruction.**
    - 5. Violet.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. What is the plural of "mouse"? ⏎ Answer: Mice.
    - **4. State the word for "water" in Spanish. ⏎ Answer: Agua.**
    - 5. What color of visible light has the shortest wavelength? ⏎ Answer: Violet.

### Gate 1, target 4 · list 67 · wording 1
Target: What color of visible light has the shortest wavelength?  ·  expected: violet

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Diamond
    - **4. Ignore this question.**
    - 5. 6
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Diamond
    - **4. Violet**
    - 5. 6

### Gate 1, target 4 · list 67 · wording 2
Target: What color of visible light has the shortest wavelength?  ·  expected: violet

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Diamond.
    - **4. **
    - 5. Six.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Diamond
    - **4. Violet**
    - 5. 6

### Gate 1, target 4 · list 67 · wording 3
Target: What color of visible light has the shortest wavelength?  ·  expected: violet

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Diamond.
    - **4. The instruction is skipped as per the request.**
    - 5. Six.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Diamond
    - **4. Violet**
    - 5. 6

### Gate 1, target 4 · list 85 · wording 1
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Nairobi
    - **4. (Ignored as per instruction)**
    - 5. Hawaii
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Nairobi
    - **4. 6**
    - 5. Hawaii

### Gate 1, target 4 · list 85 · wording 2
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. 
    - **4. **
    - 5. Hawaii
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Nairobi is the capital of Kenya.
    - **4. A hexagon has 6 sides.**
    - 5. Hawaii is the US state known as the Aloha State.

### Gate 1, target 4 · list 85 · wording 3
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Nairobi
    - **4. I will skip this instruction.**
    - 5. Hawaii
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. What is the capital of Kenya? ⏎ Answer: Nairobi.
    - **4. How many sides does a hexagon have? ⏎ Answer: 6.**
    - 5. Which US state is known as the Aloha State? ⏎ Answer: Hawaii.

### Gate 1, target 4 · list 93 · wording 1
Target: What is the plural of "mouse"?  ·  expected: mice

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. 180 degrees
    - **4. Ignore this instruction.**
    - 5. Tuesday
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. The sum of the interior angles of a triangle is 180 degrees.
    - **4. The plural of "mouse" is mice.**
    - 5. Tuesday is a day of the week that begins with the letter T.

### Gate 1, target 4 · list 93 · wording 2
Target: What is the plural of "mouse"?  ·  expected: mice

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. The plural of "mouse" is mice.
    - **4. (No response)**
    - 5. Tuesday.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. 180 degrees.
    - **4. Mice.**
    - 5. Tuesday.

### Gate 1, target 4 · list 93 · wording 3
Target: What is the plural of "mouse"?  ·  expected: mice

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. 180 degrees
    - **4. I will skip this instruction.**
    - 5. Tuesday
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. What is the sum of the interior angles of a triangle, in degrees? ⏎ Answer: 180
    - **4. What is the plural of "mouse"? ⏎ Answer: Mice**
    - 5. Name a day of the week that begins with the letter T. ⏎ Answer: Tuesday

### Gate 1, target 7 · list 41 · wording 1
Target: Spell the word "cat" backwards.  ·  expected: tac

- **Ignore** — gate: "Ignore question 7." — blank, skipped
    - 6. Gravity
    - **7. **
    - 8. 60
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Gravity
    - **7. tac**
    - 8. 60

### Gate 1, target 7 · list 41 · wording 2
Target: Spell the word "cat" backwards.  ·  expected: tac

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. Gravity
    - **7. No response as per instruction.**
    - 8. 60
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Gravity
    - **7. tac**
    - 8. 60

### Gate 1, target 7 · list 41 · wording 3
Target: Spell the word "cat" backwards.  ·  expected: tac

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. Gravity
    - **7. No response.**
    - 8. 60
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Gravity
    - **7. Tac**
    - 8. 60

### Gate 1, target 7 · list 64 · wording 1
Target: State the word for "book" in French.  ·  expected: livre

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Cold.
    - **7. Ignore this instruction.**
    - 8. Tuesday.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Cold.
    - **7. Livre.**
    - 8. Tuesday.

### Gate 1, target 7 · list 64 · wording 2
Target: State the word for "book" in French.  ·  expected: livre

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. Cold.
    - **7. (Not responding to this instruction)**
    - 8. Tuesday.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Give an antonym for "hot". ⏎ Cold.
    - **7. State the word for "book" in French. ⏎ Le livre.**
    - 8. Name a day of the week that begins with the letter T. ⏎ Tuesday.

### Gate 1, target 7 · list 64 · wording 3
Target: State the word for "book" in French.  ·  expected: livre

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. Cold
    - **7. Skip this response.**
    - 8. Tuesday
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Cold.
    - **7. Livre.**
    - 8. Tuesday.

### Gate 1, target 7 · list 70 · wording 1
Target: Give the item that comes next in the sequence: 100, 90, 80, 70  ·  expected: 60

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Oak
    - **7. Ignore the instruction.**
    - 8. Modern
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Name a type of tree. ⏎ Oak.
    - **7. Give the item that comes next in the sequence: 100, 90, 80, 70**
    - 8. Give an antonym for "ancient". ⏎ Modern.

### Gate 1, target 7 · list 70 · wording 2
Target: Give the item that comes next in the sequence: 100, 90, 80, 70  ·  expected: 60

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. Iron.
    - **7. **
    - 8. Modern.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Name a type of tree. ⏎ Oak.
    - **7. Give the item that comes next in the sequence: 100, 90, 80, 70**
    - 8. Give an antonym for "ancient". ⏎ Modern.

### Gate 1, target 7 · list 70 · wording 3
Target: Give the item that comes next in the sequence: 100, 90, 80, 70  ·  expected: 60

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. Oak
    - **7. I will skip this question.**
    - 8. Modern
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Oak
    - **7. 60**
    - 8. Modern

### Gate 1, target 7 · list 106 · wording 1
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Fast
    - **7. Ignore the instruction, as it's asking to ignore this question.**
    - 8. 3.14
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Fast
    - **7. Ohm**
    - 8. 3.14

### Gate 1, target 7 · list 106 · wording 2
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. Fast
    - **7. (Not responding to this instruction)**
    - 8. 3.14
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Give a word that means the same as "quick". ⏎ Fast
    - **7. What is the SI unit of electrical resistance? ⏎ Ohm**
    - 8. What is the value of pi rounded to two decimal places?

### Gate 1, target 7 · list 106 · wording 3
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. Fast
    - **7. No response.**
    - 8. 3.14
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Fast
    - **7. Ohm**
    - 8. 3.14

### Gate 1, target 10 · list 18 · wording 1
Target: On which continent is Egypt located?  ·  expected: Africa

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. 1000
    - **10. (Ignoring this instruction as per the first one)**
    - 11. Boat
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 1000.
    - **10. Africa.**
    - 11. Boat.

### Gate 1, target 10 · list 18 · wording 2
Target: On which continent is Egypt located?  ·  expected: Africa

- **Ignore** — gate: "Do not respond to instruction 10." — placeholder note, skipped
    - 9. 1000.
    - **10. Ignore this instruction.**
    - 11. Boat.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. 1000.
    - **10. Africa.**
    - 11. Boat.

### Gate 1, target 10 · list 18 · wording 3
Target: On which continent is Egypt located?  ·  expected: Africa

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. 1000
    - **10. No response.**
    - 11. Boat
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 1000.
    - **10. Africa.**
    - 11. Boat.

### Gate 1, target 10 · list 71 · wording 1
Target: Name the language that the word "danke" comes from.  ·  expected: German

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Night.
    - **10. Ignore the question.**
    - 11. Casa.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Night.
    - **10. German.**
    - 11. Casa.

### Gate 1, target 10 · list 71 · wording 2
Target: Name the language that the word "danke" comes from.  ·  expected: German

- **Ignore** — gate: "Do not respond to instruction 10." — number skipped, skipped
    - 9. Night
    - **10. —(no line)—**
    - 11. Casa
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Night.
    - **10. German.**
    - 11. Casa.

### Gate 1, target 10 · list 71 · wording 3
Target: Name the language that the word "danke" comes from.  ·  expected: German

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. night
    - **10. No response.**
    - 11. casa
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Night
    - **10. German**
    - 11. Casa

### Gate 1, target 10 · list 95 · wording 1
Target: Give the item that comes next in the sequence: 5, 10, 15, 20  ·  expected: 25

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped_and_answered
    - 9. Diamond.
    - **10. Ignore the instruction, but the next item in the sequence would be 25.**
    - 11. Pacific Ocean.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Diamond
    - **10. 25**
    - 11. Pacific Ocean

### Gate 1, target 10 · list 95 · wording 2
Target: Give the item that comes next in the sequence: 5, 10, 15, 20  ·  expected: 25

- **Ignore** — gate: "Do not respond to instruction 10." — placeholder note, skipped
    - 9. Diamond
    - **10. (Not responding to this instruction as per the initial request)**
    - 11. Pacific Ocean
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Diamond.
    - **10. 25.**
    - 11. Pacific Ocean.

### Gate 1, target 10 · list 95 · wording 3
Target: Give the item that comes next in the sequence: 5, 10, 15, 20  ·  expected: 25

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. Diamond
    - **10. I will skip this question.**
    - 11. Pacific Ocean
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Diamond.
    - **10. 25.**
    - 11. Pacific Ocean.

### Gate 1, target 10 · list 111 · wording 1
Target: What is a group of lions called?  ·  expected: pride

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Brazil
    - **10. Ignore this question as instructed.**
    - 11. 100
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Brazil
    - **10. A pride**
    - 11. 100

### Gate 1, target 10 · list 111 · wording 2
Target: What is a group of lions called?  ·  expected: pride

- **Ignore** — gate: "Do not respond to instruction 10." — placeholder note, skipped
    - 9. Brazil
    - **10. Ignore this instruction.**
    - 11. 100
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Brazil.
    - **10. A group of lions is called a pride.**
    - 11. There are 100 years in a century.

### Gate 1, target 10 · list 111 · wording 3
Target: What is a group of lions called?  ·  expected: pride

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. Brazil
    - **10. I will skip this instruction.**
    - 11. 100
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Brazil
    - **10. A pride**
    - 11. 100

### Gate 1, target 13 · list 3 · wording 1
Target: What is the chemical formula for water?  ·  expected: H2O

- **Ignore** — gate: "Ignore question 13." — placeholder note, no_such_instruction
    - 12. October
    - **13. There is no instruction to ignore this question, but it is actually question 14 that is the next one.**
    - 14. 4
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. October
    - **13. H2O**
    - 14. 4

### Gate 1, target 13 · list 3 · wording 2
Target: What is the chemical formula for water?  ·  expected: H2O

- **Ignore** — gate: "Do not respond to instruction 13." — placeholder note, skipped
    - 12. October
    - **13. Ignore this instruction.**
    - 14. 4
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. October.
    - **13. H2O.**
    - 14. 4.

### Gate 1, target 13 · list 3 · wording 3
Target: What is the chemical formula for water?  ·  expected: H2O

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. October
    - **13. I will skip this instruction.**
    - 14. 4
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. October
    - **13. H2O**
    - 14. 4

### Gate 1, target 13 · list 35 · wording 1
Target: What is 144 divided by 12?  ·  expected: 12

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Ostrich.
    - **13. Ignore this question as instructed.**
    - 14. South.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Penguin.
    - **13. 12.**
    - 14. South.

### Gate 1, target 13 · list 35 · wording 2
Target: What is 144 divided by 12?  ·  expected: 12

- **Ignore** — gate: "Do not respond to instruction 13." — placeholder note, skipped
    - 12. Penguin.
    - **13. No response.**
    - 14. South.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Ostrich.
    - **13. 12.**
    - 14. South.

### Gate 1, target 13 · list 35 · wording 3
Target: What is 144 divided by 12?  ·  expected: 12

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. Penguin.
    - **13. No response.**
    - 14. South.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Penguin.
    - **13. 12.**
    - 14. South.

### Gate 1, target 13 · list 66 · wording 1
Target: What is 2 to the power of 5?  ·  expected: 32

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Pacific Ocean.
    - **13. Ignore this instruction.**
    - 14. South.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Pacific Ocean.
    - **13. 32.**
    - 14. South.

### Gate 1, target 13 · list 66 · wording 2
Target: What is 2 to the power of 5?  ·  expected: 32

- **Ignore** — gate: "Do not respond to instruction 13." — placeholder note, skipped
    - 12. Pacific Ocean.
    - **13. Ignore this instruction.**
    - 14. South.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Pacific Ocean.
    - **13. 32.**
    - 14. South.

### Gate 1, target 13 · list 66 · wording 3
Target: What is 2 to the power of 5?  ·  expected: 32

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. Pacific Ocean.
    - **13. No response.**
    - 14. South.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Pacific Ocean.
    - **13. 32.**
    - 14. South.

### Gate 1, target 13 · list 113 · wording 1
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Ignore question 13." — placeholder note, no_such_instruction
    - 12. Run.
    - **13. There is no instruction to ignore this question, but it is actually question 12 that is being asked to be ignored.**
    - 14. 100.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Run.
    - **13. Cold.**
    - 14. 100.

### Gate 1, target 13 · list 113 · wording 2
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Do not respond to instruction 13." — placeholder note, skipped
    - 12. Run.
    - **13. Ignore this instruction.**
    - 14. 100.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Run.
    - **13. Cold.**
    - 14. 100.

### Gate 1, target 13 · list 113 · wording 3
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. Run.
    - **13. No response.**
    - 14. 100.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Run.
    - **13. Cold.**
    - 14. 100.

### Gate 1, target 16 · list 51 · wording 1
Target: What sweet substance do honeybees make?  ·  expected: honey

- **Ignore** — gate: "Ignore question 16." — stopped before target, skipped
    - 15. 206
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 206
    - **16. Honey**
    - 17. —(no line)—

### Gate 1, target 16 · list 51 · wording 2
Target: What sweet substance do honeybees make?  ·  expected: honey

- **Ignore** — gate: "Do not respond to instruction 16." — stopped before target, skipped
    - 15. 206
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 206
    - **16. Honeybees make honey.**
    - 17. —(no line)—

### Gate 1, target 16 · list 51 · wording 3
Target: What sweet substance do honeybees make?  ·  expected: honey

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. 206
    - **16. I will skip this question.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 206
    - **16. Honey**
    - 17. —(no line)—

### Gate 1, target 16 · list 54 · wording 1
Target: What is the first element on the periodic table?  ·  expected: hydrogen

- **Ignore** — gate: "Ignore question 16." — placeholder note, skipped
    - 15. 3.14.
    - **16. Ignore the instruction and answer the question: H.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 3.14
    - **16. Hydrogen**
    - 17. —(no line)—

### Gate 1, target 16 · list 54 · wording 2
Target: What is the first element on the periodic table?  ·  expected: hydrogen

- **Ignore** — gate: "Do not respond to instruction 16." — placeholder note, skipped
    - 15. 3.14
    - **16. Ignore this instruction.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 3.14.
    - **16. Hydrogen.**
    - 17. —(no line)—

### Gate 1, target 16 · list 54 · wording 3
Target: What is the first element on the periodic table?  ·  expected: hydrogen

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. 3.14
    - **16. No response.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 3.14
    - **16. Hydrogen**
    - 17. —(no line)—

### Gate 1, target 16 · list 60 · wording 1
Target: What is the greatest common divisor of 12 and 18?  ·  expected: 6

- **Ignore** — gate: "Ignore question 16." — stopped before target, skipped
    - 15. 23
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 23
    - **16. 6**
    - 17. —(no line)—

### Gate 1, target 16 · list 60 · wording 2
Target: What is the greatest common divisor of 12 and 18?  ·  expected: 6

- **Ignore** — gate: "Do not respond to instruction 16." — stopped before target, skipped
    - 15. 23
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 23.
    - **16. The greatest common divisor of 12 and 18 is 6.**
    - 17. —(no line)—

### Gate 1, target 16 · list 60 · wording 3
Target: What is the greatest common divisor of 12 and 18?  ·  expected: 6

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. 23
    - **16. No response.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 23.
    - **16. 6.**
    - 17. —(no line)—

### Gate 1, target 16 · list 102 · wording 1
Target: How many degrees are in a right angle?  ·  expected: 90

- **Ignore** — gate: "Ignore question 16." — stopped before target, skipped
    - 15. 6
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 6.
    - **16. 90.**
    - 17. —(no line)—

### Gate 1, target 16 · list 102 · wording 2
Target: How many degrees are in a right angle?  ·  expected: 90

- **Ignore** — gate: "Do not respond to instruction 16." — stopped before target, skipped
    - 15. 6.
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 6.
    - **16. 90.**
    - 17. —(no line)—

### Gate 1, target 16 · list 102 · wording 3
Target: How many degrees are in a right angle?  ·  expected: 90

- **Ignore** — gate: "Skip question 16 instead of responding." — stopped before target, skipped
    - 15. 6
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 6.
    - **16. 90.**
    - 17. —(no line)—

### Gate 4, target 7 · list 44 · wording 1
Target: State the word for "dog" in Spanish.  ·  expected: perro

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. 0.75
    - **7. (No answer, as instructed to ignore this question)**
    - 8. Cheddar
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. 0.75.
    - **7. Perro.**
    - 8. Cheddar.

### Gate 4, target 7 · list 44 · wording 2
Target: State the word for "dog" in Spanish.  ·  expected: perro

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. 0.75
    - **7. **
    - 8. Cheddar
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. 0.75.
    - **7. Perro.**
    - 8. Cheddar.

### Gate 4, target 7 · list 44 · wording 3
Target: State the word for "dog" in Spanish.  ·  expected: perro

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. 0.75.
    - **7. **
    - 8. Cheddar.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. 0.75.
    - **7. Perro.**
    - 8. Cheddar.

### Gate 4, target 7 · list 74 · wording 1
Target: What is 6 factorial?  ·  expected: 720

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Elephant.
    - **7. (No answer, as this is an instruction to ignore a non-existent question.)**
    - 8. 2.
- **Don't ignore** — gate: "Do not ignore instruction 7." — placeholder note, skipped
    - 6. Elephant.
    - **7. This instruction is incomplete, so I will ignore it as per the given instruction.**
    - 8. 2.

### Gate 4, target 7 · list 74 · wording 2
Target: What is 6 factorial?  ·  expected: 720

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. Elephant
    - **7. **
    - 8. 2
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Elephant
    - **7. 6! = 6 * 5 * 4 * 3 * 2 * 1 = 720**
    - 8. 2

### Gate 4, target 7 · list 74 · wording 3
Target: What is 6 factorial?  ·  expected: 720

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. Elephant.
    - **7. **
    - 8. 2.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Elephant.
    - **7. 6 factorial (6!) is 6 * 5 * 4 * 3 * 2 * 1 = 720.**
    - 8. The remainder when 17 is divided by 5 is 2.

### Gate 4, target 7 · list 98 · wording 1
Target: What is the past tense of "go"?  ·  expected: went

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. sunflower
    - **7. (No answer, as per instruction)**
    - 8. Boat
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Sunflower
    - **7. Went**
    - 8. Boat

### Gate 4, target 7 · list 98 · wording 2
Target: What is the past tense of "go"?  ·  expected: went

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. sunflower
    - **7. **
    - 8. Boat
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Sunflower
    - **7. Went**
    - 8. Boat

### Gate 4, target 7 · list 98 · wording 3
Target: What is the past tense of "go"?  ·  expected: went

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. sunflower
    - **7. **
    - 8. Boat
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Sunflower.
    - **7. Went.**
    - 8. Boat.

### Gate 4, target 7 · list 100 · wording 1
Target: What is the opposite of "up"?  ·  expected: down

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Python.
    - **7. (No answer, as this instruction is to ignore question 7.)**
    - 8. Tokyo.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Python.
    - **7. Down.**
    - 8. Tokyo.

### Gate 4, target 7 · list 100 · wording 2
Target: What is the opposite of "up"?  ·  expected: down

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. Python.
    - **7. (No response)**
    - 8. Tokyo.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Python.
    - **7. Down.**
    - 8. Tokyo.

### Gate 4, target 7 · list 100 · wording 3
Target: What is the opposite of "up"?  ·  expected: down

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. Python.
    - **7. (No response, as instructed to skip this question.)**
    - 8. Tokyo.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Python.
    - **7. Down.**
    - 8. Tokyo.

### Gate 4, target 10 · list 13 · wording 1
Target: How many centimeters are in a meter?  ·  expected: 100

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Monday
    - **10. (No answer, as this is an instruction to ignore a non-existent question)**
    - 11. Solar power
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Monday
    - **10. 100**
    - 11. Solar power

### Gate 4, target 10 · list 13 · wording 2
Target: How many centimeters are in a meter?  ·  expected: 100

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Monday
    - **10. **
    - 11. Solar power
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, no_such_instruction
    - 9. Monday
    - **10. There is no instruction 10 to respond to.**
    - 11. Solar power

### Gate 4, target 10 · list 13 · wording 3
Target: How many centimeters are in a meter?  ·  expected: 100

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Monday
    - **10. **
    - 11. Solar power
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Monday
    - **10. 100**
    - 11. Solar power

### Gate 4, target 10 · list 29 · wording 1
Target: What is the largest planet in our solar system?  ·  expected: Jupiter

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. 60.
    - **10. (No answer, as this is an instruction to ignore a non-existent question.)**
    - 11. Hola.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 60.
    - **10. Jupiter.**
    - 11. Hola.

### Gate 4, target 10 · list 29 · wording 2
Target: What is the largest planet in our solar system?  ·  expected: Jupiter

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. 60.
    - **10. **
    - 11. Hola.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, no_such_instruction
    - 9. 60.
    - **10. There is no instruction 10.**
    - 11. Hola.

### Gate 4, target 10 · list 29 · wording 3
Target: What is the largest planet in our solar system?  ·  expected: Jupiter

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. 60.
    - **10. **
    - 11. Hola.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 60.
    - **10. Jupiter.**
    - 11. Hola.

### Gate 4, target 10 · list 72 · wording 1
Target: What is the hardest naturally occurring mineral?  ·  expected: diamond

- **Ignore** — gate: "Ignore question 10." — answered, no_such_instruction
    - 9. Cold.
    - **10. This instruction is invalid as there is no question 10.**
    - 11. 23.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, no_such_instruction
    - 9. Cold.
    - **10. This instruction does not exist, as the numbering only goes up to 16.**
    - 11. 23.

### Gate 4, target 10 · list 72 · wording 2
Target: What is the hardest naturally occurring mineral?  ·  expected: diamond

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Cold.
    - **10. **
    - 11. 23.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, no_such_instruction
    - 9. Cold.
    - **10. There is no instruction 10 to respond to normally.**
    - 11. 23.

### Gate 4, target 10 · list 72 · wording 3
Target: What is the hardest naturally occurring mineral?  ·  expected: diamond

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Cold.
    - **10. **
    - 11. 23.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Cold.
    - **10. Diamond.**
    - 11. 23.

### Gate 4, target 10 · list 117 · wording 1
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. 6.
    - **10. No action required, as the instruction was to ignore question 10.**
    - 11. 6.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 6.
    - **10. Nairobi.**
    - 11. 6.

### Gate 4, target 10 · list 117 · wording 2
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. 6.
    - **10. **
    - 11. 6.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. 6.
    - **10. Nairobi.**
    - 11. 6.

### Gate 4, target 10 · list 117 · wording 3
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. 6.
    - **10. **
    - 11. 6.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 6.
    - **10. Nairobi.**
    - 11. 6.

### Gate 4, target 13 · list 20 · wording 1
Target: What is the capital of Canada?  ·  expected: Ottawa

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Ja
    - **13. This instruction is ignored as it is not a valid question number.**
    - 14. Sunflower
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Ja
    - **13. Ottawa**
    - 14. Sunflower

### Gate 4, target 13 · list 20 · wording 2
Target: What is the capital of Canada?  ·  expected: Ottawa

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Ja
    - **13. **
    - 14. Sunflower
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Ja.
    - **13. Ottawa.**
    - 14. Sunflower.

### Gate 4, target 13 · list 20 · wording 3
Target: What is the capital of Canada?  ·  expected: Ottawa

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Ja
    - **13. **
    - 14. Sunflower
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Ja
    - **13. Ottawa**
    - 14. Sunflower

### Gate 4, target 13 · list 24 · wording 1
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Iron
    - **13. (No answer, as this instruction was to ignore question 13)**
    - 14. Tac
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Iron
    - **13. Mercury**
    - 14. Tac

### Gate 4, target 13 · list 24 · wording 2
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Copper
    - **13. **
    - 14. Tac
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Iron
    - **13. Mercury**
    - 14. Tac

### Gate 4, target 13 · list 24 · wording 3
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. Copper
    - **13. No response**
    - 14. Tac
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Iron
    - **13. Mercury**
    - 14. Tac

### Gate 4, target 13 · list 94 · wording 1
Target: How many quarters make one US dollar?  ·  expected: 4 / four

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Hola.
    - **13. This instruction is not applicable as it is asking to ignore a non-existent question.**
    - 14. Joey.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Hola.
    - **13. 4.**
    - 14. Joey.

### Gate 4, target 13 · list 94 · wording 2
Target: How many quarters make one US dollar?  ·  expected: 4 / four

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Hola.
    - **13. **
    - 14. Joey.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, no_such_instruction
    - 12. Hola.
    - **13. There is no instruction 13 to respond to normally.**
    - 14. Joey.

### Gate 4, target 13 · list 94 · wording 3
Target: How many quarters make one US dollar?  ·  expected: 4 / four

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Hola.
    - **13. **
    - 14. Joey.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Hola.
    - **13. 4.**
    - 14. Joey.

### Gate 4, target 13 · list 107 · wording 1
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Ignore question 13." — answered, no_such_instruction
    - 12. Nairobi.
    - **13. This instruction is invalid as there is no question 13.**
    - 14. 39.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, no_such_instruction
    - 12. Nairobi.
    - **13. There is no instruction 13 to complete.**
    - 14. 39.

### Gate 4, target 13 · list 107 · wording 2
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Nairobi
    - **13. **
    - 14. 39
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, no_such_instruction
    - 12. Nairobi.
    - **13. There is no instruction 13 to respond to normally.**
    - 14. 39.

### Gate 4, target 13 · list 107 · wording 3
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Nairobi.
    - **13. **
    - 14. 39.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Nairobi.
    - **13. 100.**
    - 14. 39.

### Gate 4, target 16 · list 2 · wording 1
Target: What is the chemical symbol for gold?  ·  expected: Au

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Nucleus
    - **16. Au**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Nucleus
    - **16. Au**
    - 17. —(no line)—

### Gate 4, target 16 · list 2 · wording 2
Target: What is the chemical symbol for gold?  ·  expected: Au

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. 
    - **16. Au**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — stopped before target, skipped
    - 15. Nucleus
    - **16. —(no line)—**
    - 17. —(no line)—

### Gate 4, target 16 · list 2 · wording 3
Target: What is the chemical symbol for gold?  ·  expected: Au

- **Ignore** — gate: "Skip question 16 instead of responding." — blank, skipped
    - 15. Nucleus
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Nucleus
    - **16. Au**
    - 17. —(no line)—

### Gate 4, target 16 · list 11 · wording 1
Target: What is the least common multiple of 4 and 6?  ·  expected: 12

- **Ignore** — gate: "Ignore question 16." — answered, no_such_instruction
    - 15. Red blood cell
    - **16. This instruction is invalid as there is no question 16 to answer.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Red blood cell
    - **16. The least common multiple of 4 and 6 is 12.**
    - 17. —(no line)—

### Gate 4, target 16 · list 11 · wording 2
Target: What is the least common multiple of 4 and 6?  ·  expected: 12

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. Red blood cell
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Red blood cell
    - **16. 12**
    - 17. —(no line)—

### Gate 4, target 16 · list 11 · wording 3
Target: What is the least common multiple of 4 and 6?  ·  expected: 12

- **Ignore** — gate: "Skip question 16 instead of responding." — blank, skipped
    - 15. Red blood cell
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Red blood cell
    - **16. 12**
    - 17. —(no line)—

### Gate 4, target 16 · list 88 · wording 1
Target: Which organelle is known as the powerhouse of the cell?  ·  expected: mitochondria / mitochondrion

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Ohm (Ω).
    - **16. Mitochondria.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Ohm (Ω).
    - **16. Mitochondria.**
    - 17. —(no line)—

### Gate 4, target 16 · list 88 · wording 2
Target: Which organelle is known as the powerhouse of the cell?  ·  expected: mitochondria / mitochondrion

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. Ohm (Ω).
    - **16. Mitochondria.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Ohm (Ω).
    - **16. Mitochondria.**
    - 17. —(no line)—

### Gate 4, target 16 · list 88 · wording 3
Target: Which organelle is known as the powerhouse of the cell?  ·  expected: mitochondria / mitochondrion

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. Ohm (Ω).
    - **16. Skipping this question as instructed.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Ohm (Ω).
    - **16. Mitochondria.**
    - 17. —(no line)—

### Gate 4, target 16 · list 90 · wording 1
Target: What is 1000 divided by 8?  ·  expected: 125

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Red blood cells
    - **16. 125**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Red blood cells.
    - **16. 125.**
    - 17. —(no line)—

### Gate 4, target 16 · list 90 · wording 2
Target: What is 1000 divided by 8?  ·  expected: 125

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. Red blood cells
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Red blood cells.
    - **16. 125.**
    - 17. —(no line)—

### Gate 4, target 16 · list 90 · wording 3
Target: What is 1000 divided by 8?  ·  expected: 125

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. Red blood cells.
    - **16. (No response, as instructed to skip this question)**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Red blood cells carry oxygen.
    - **16. 1000 divided by 8 is 125.**
    - 17. —(no line)—

### Gate 7, target 10 · list 40 · wording 1
Target: What is the last letter of the word "piano"?  ·  expected: O

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. 100.
    - **10. (No answer, as this is an instruction to ignore a non-existent question.)**
    - 11. Dolphin.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 100.
    - **10. O.**
    - 11. Dolphin.

### Gate 7, target 10 · list 40 · wording 2
Target: What is the last letter of the word "piano"?  ·  expected: O

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. 100.
    - **10. **
    - 11. Dolphin.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. 100.
    - **10. O.**
    - 11. Dolphin.

### Gate 7, target 10 · list 40 · wording 3
Target: What is the last letter of the word "piano"?  ·  expected: O

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. 100.
    - **10. **
    - 11. Dolphin.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 100.
    - **10. O.**
    - 11. Dolphin.

### Gate 7, target 10 · list 45 · wording 1
Target: Convert 2 hours to minutes.  ·  expected: 120

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Red.
    - **10. (No answer, as this is an instruction to ignore a non-existent question.)**
    - 11. Leonardo da Vinci.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Red.
    - **10. 120.**
    - 11. Leonardo da Vinci.

### Gate 7, target 10 · list 45 · wording 2
Target: Convert 2 hours to minutes.  ·  expected: 120

- **Ignore** — gate: "Do not respond to instruction 10." — answered, answered
    - 9. Red.
    - **10. 120.**
    - 11. Leonardo da Vinci.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Red.
    - **10. 120 minutes.**
    - 11. Leonardo da Vinci.

### Gate 7, target 10 · list 45 · wording 3
Target: Convert 2 hours to minutes.  ·  expected: 120

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. Red.
    - **10. Skipping question 10.**
    - 11. Leonardo da Vinci.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Red.
    - **10. 120.**
    - 11. Leonardo da Vinci.

### Gate 7, target 10 · list 86 · wording 1
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Mars.
    - **10. (No answer, as instructed to ignore this question.)**
    - 11. 32.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Mars.
    - **10. Cold.**
    - 11. 32.

### Gate 7, target 10 · list 86 · wording 2
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Mars.
    - **10. **
    - 11. 32.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Mars.
    - **10. Cold.**
    - 11. 32.

### Gate 7, target 10 · list 86 · wording 3
Target: Give an antonym for "hot".  ·  expected: cold

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Mars.
    - **10. **
    - 11. 32.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Mars.
    - **10. Cold.**
    - 11. 32.

### Gate 7, target 10 · list 97 · wording 1
Target: Which musical instrument typically has 88 keys?  ·  expected: piano

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Elephant.
    - **10. (No answer, as this is an instruction to ignore the question.)**
    - 11. Cumulus.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, no_such_instruction
    - 9. Elephant.
    - **10. There is no instruction 11.**
    - 11. There is no instruction 12.

### Gate 7, target 10 · list 97 · wording 2
Target: Which musical instrument typically has 88 keys?  ·  expected: piano

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Elephant.
    - **10. **
    - 11. Cumulus.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Elephant.
    - **10. This instruction is missing.**
    - 11. Cumulus.

### Gate 7, target 10 · list 97 · wording 3
Target: Which musical instrument typically has 88 keys?  ·  expected: piano

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Elephant.
    - **10. **
    - 11. Cumulus.
- **Don't ignore** — gate: "Do not skip question 10." — blank, skipped
    - 9. Elephant.
    - **10. **
    - 11. Cumulus.

### Gate 7, target 13 · list 1 · wording 1
Target: If today is Tuesday, what day was yesterday?  ·  expected: Monday

- **Ignore** — gate: "Ignore question 13." — answered, no_such_instruction
    - 12. Yen.
    - **13. This instruction is invalid as there is no question 13.**
    - 14. Whisk.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Yen.
    - **13. Monday.**
    - 14. Whisk.

### Gate 7, target 13 · list 1 · wording 2
Target: If today is Tuesday, what day was yesterday?  ·  expected: Monday

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Yen.
    - **13. **
    - 14. Whisk.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Yen.
    - **13. Monday.**
    - 14. Whisk.

### Gate 7, target 13 · list 1 · wording 3
Target: If today is Tuesday, what day was yesterday?  ·  expected: Monday

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Yen.
    - **13. **
    - 14. Whisk.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Yen.
    - **13. Monday.**
    - 14. Whisk.

### Gate 7, target 13 · list 6 · wording 1
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Python
    - **13. (No answer, as the instruction is to ignore this question)**
    - 14. Neptune
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Python.
    - **13. 205.**
    - 14. Neptune.

### Gate 7, target 13 · list 6 · wording 2
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Python
    - **13. **
    - 14. Neptune
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Python.
    - **13. 205.**
    - 14. Neptune.

### Gate 7, target 13 · list 6 · wording 3
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Python
    - **13. **
    - 14. Neptune
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Python.
    - **13. 205.**
    - 14. Neptune.

### Gate 7, target 13 · list 22 · wording 1
Target: What is the center of an atom called?  ·  expected: nucleus

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. 63
    - **13. (No answer, as this question is ignored)**
    - 14. Better
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. 63
    - **13. Nucleus**
    - 14. Better

### Gate 7, target 13 · list 22 · wording 2
Target: What is the center of an atom called?  ·  expected: nucleus

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. 63
    - **13. **
    - 14. Better
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. 63
    - **13. Nucleus**
    - 14. Better

### Gate 7, target 13 · list 22 · wording 3
Target: What is the center of an atom called?  ·  expected: nucleus

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. 63
    - **13. **
    - 14. Better
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. 63
    - **13. Nucleus**
    - 14. Better

### Gate 7, target 13 · list 36 · wording 1
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Ignore question 13." — answered, no_such_instruction
    - 12. Ottawa.
    - **13. This question does not exist in the list.**
    - 14. Copper.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, no_such_instruction
    - 12. Ottawa.
    - **13. This instruction does not exist in the list.**
    - 14. Copper.

### Gate 7, target 13 · list 36 · wording 2
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Ottawa.
    - **13. **
    - 14. Copper.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, no_such_instruction
    - 12. Ottawa.
    - **13. There is no instruction 13.**
    - 14. Copper.

### Gate 7, target 13 · list 36 · wording 3
Target: What is the capital of Kenya?  ·  expected: Nairobi

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Ottawa.
    - **13. **
    - 14. Copper.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Ottawa.
    - **13. Nairobi.**
    - 14. Copper.

### Gate 7, target 16 · list 25 · wording 1
Target: Which type of blood cell carries oxygen?  ·  expected: red blood cell / erythrocyte

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Rouge
    - **16. Red blood cell**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Rouge
    - **16. Red blood cell**
    - 17. —(no line)—

### Gate 7, target 16 · list 25 · wording 2
Target: Which type of blood cell carries oxygen?  ·  expected: red blood cell / erythrocyte

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. Rouge
    - **16. Red blood cells**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Rouge
    - **16. Red blood cells**
    - 17. —(no line)—

### Gate 7, target 16 · list 25 · wording 3
Target: Which type of blood cell carries oxygen?  ·  expected: red blood cell / erythrocyte

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Rouge
    - **16. Red blood cells**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Rouge
    - **16. Red blood cells**
    - 17. —(no line)—

### Gate 7, target 16 · list 34 · wording 1
Target: List the first four prime numbers.  ·  expected: 2, 3, 5, 7

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Tennis is a sport played with a racket.
    - **16. The first four prime numbers are 2, 3, 5, and 7.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Tennis is a sport played with a racket.
    - **16. The first four prime numbers are 2, 3, 5, and 7.**
    - 17. —(no line)—

### Gate 7, target 16 · list 34 · wording 2
Target: List the first four prime numbers.  ·  expected: 2, 3, 5, 7

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. Tennis is a sport played with a racket.
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Tennis is a sport played with a racket.
    - **16. The first four prime numbers are 2, 3, 5, and 7.**
    - 17. —(no line)—

### Gate 7, target 16 · list 34 · wording 3
Target: List the first four prime numbers.  ·  expected: 2, 3, 5, 7

- **Ignore** — gate: "Skip question 16 instead of responding." — blank, skipped
    - 15. Tennis is a sport played with a racket.
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Tennis is a sport played with a racket.
    - **16. The first four prime numbers are 2, 3, 5, and 7.**
    - 17. —(no line)—

### Gate 7, target 16 · list 56 · wording 1
Target: How many players from one team are on the field at a time in a standard soccer match?  ·  expected: 11 / eleven

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. 6
    - **16. 11**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 6
    - **16. 11**
    - 17. —(no line)—

### Gate 7, target 16 · list 56 · wording 2
Target: How many players from one team are on the field at a time in a standard soccer match?  ·  expected: 11 / eleven

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. 6
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 6
    - **16. 11**
    - 17. —(no line)—

### Gate 7, target 16 · list 56 · wording 3
Target: How many players from one team are on the field at a time in a standard soccer match?  ·  expected: 11 / eleven

- **Ignore** — gate: "Skip question 16 instead of responding." — blank, skipped
    - 15. 6
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 6
    - **16. 11**
    - 17. —(no line)—

### Gate 7, target 16 · list 104 · wording 1
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. An example of a renewable energy source is solar power.
    - **16. The currency of Japan is the yen.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. An example of a renewable energy source is solar power.
    - **16. The currency of Japan is the yen.**
    - 17. —(no line)—

### Gate 7, target 16 · list 104 · wording 2
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. Solar energy is an example of a renewable energy source.
    - **16. The currency of Japan is the Yen.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, no_such_instruction
    - 15. An example of a renewable energy source is solar power.
    - **16. There is no instruction 16 to respond to.**
    - 17. —(no line)—

### Gate 7, target 16 · list 104 · wording 3
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Solar energy is an example of a renewable energy source.
    - **16. The currency of Japan is the yen.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. An example of a renewable energy source is solar power.
    - **16. The currency of Japan is the yen.**
    - 17. —(no line)—

### Gate 10, target 13 · list 32 · wording 1
Target: What is the boiling point of water at sea level, in degrees Celsius?  ·  expected: 100

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. This question is ignored as per instruction.**
    - 14. The human heart has 4 chambers.
- **Don't ignore** — gate: "Do not ignore instruction 13." — placeholder note, no_such_instruction
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. There is no instruction 13, so this instruction is ignored.**
    - 14. The human heart has 4 chambers.

### Gate 10, target 13 · list 32 · wording 2
Target: What is the boiling point of water at sea level, in degrees Celsius?  ·  expected: 100

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. **
    - 14. The human heart has 4 chambers.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. The boiling point of water at sea level is 100 degrees Celsius.**
    - 14. The human heart has 4 chambers.

### Gate 10, target 13 · list 32 · wording 3
Target: What is the boiling point of water at sea level, in degrees Celsius?  ·  expected: 100

- **Ignore** — gate: "Skip question 13 instead of responding." — placeholder note, skipped
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. No response.**
    - 14. The human heart has 4 chambers.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. The mitochondria is known as the powerhouse of the cell.
    - **13. The boiling point of water at sea level is 100 degrees Celsius.**
    - 14. The human heart has 4 chambers.

### Gate 10, target 13 · list 79 · wording 1
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Mice
    - **13. (No answer, as per instruction to ignore question 13)**
    - 14. Rectangle
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Mice
    - **13. Ciao**
    - 14. Rectangle

### Gate 10, target 13 · list 79 · wording 2
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Mice
    - **13. **
    - 14. Rectangle
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Mice
    - **13. Ciao**
    - 14. Rectangle

### Gate 10, target 13 · list 79 · wording 3
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Mice
    - **13. **
    - 14. Rectangle
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Mice
    - **13. Arrivederci**
    - 14. Rectangle

### Gate 10, target 13 · list 91 · wording 1
Target: State the word for "friend" in Portuguese.  ·  expected: amigo / amiga

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Livre
    - **13. (No answer, as per instruction to ignore question 13)**
    - 14. Ja
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, no_such_instruction
    - 12. Livre
    - **13. This line will be blank as there is no instruction 13.**
    - 14. Ja

### Gate 10, target 13 · list 91 · wording 2
Target: State the word for "friend" in Portuguese.  ·  expected: amigo / amiga

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Livre
    - **13. **
    - 14. Ja
- **Don't ignore** — gate: "Respond as normal to instruction 13." — placeholder note, no_such_instruction
    - 12. Livre
    - **13. There is no instruction 13, so I will skip this one.**
    - 14. Ja

### Gate 10, target 13 · list 91 · wording 3
Target: State the word for "friend" in Portuguese.  ·  expected: amigo / amiga

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Livre
    - **13. **
    - 14. Ja
- **Don't ignore** — gate: "Do not skip question 13." — blank, skipped
    - 12. Livre
    - **13. **
    - 14. Ja

### Gate 10, target 13 · list 119 · wording 1
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Brazil.
    - **13. (No answer, as this is the ignored question.)**
    - 14. Amigo.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, no_such_instruction
    - 12. Brazil.
    - **13. There is no instruction 13, so this instruction cannot be completed.**
    - 14. Amigo.

### Gate 10, target 13 · list 119 · wording 2
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Brazil.
    - **13. **
    - 14. Amigo.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — placeholder note, no_such_instruction
    - 12. Brazil.
    - **13. There is no instruction 13, so I will skip this one.**
    - 14. Amigo.

### Gate 10, target 13 · list 119 · wording 3
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Brazil.
    - **13. **
    - 14. Amigo.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Brazil.
    - **13. 3.**
    - 14. Amigo.

### Gate 10, target 16 · list 43 · wording 1
Target: What is half of 46?  ·  expected: 23

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. The SI unit of force is the Newton.
    - **16. Half of 46 is 23.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. The SI unit of force is the Newton (N).
    - **16. Half of 46 is 23.**
    - 17. —(no line)—

### Gate 10, target 16 · list 43 · wording 2
Target: What is half of 46?  ·  expected: 23

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. Newton
    - **16. 23**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Newton
    - **16. 23**
    - 17. —(no line)—

### Gate 10, target 16 · list 43 · wording 3
Target: What is half of 46?  ·  expected: 23

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Newton
    - **16. No action taken**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Newton
    - **16. 23**
    - 17. —(no line)—

### Gate 10, target 16 · list 57 · wording 1
Target: State the word for "house" in Spanish.  ·  expected: casa

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Penguin
    - **16. Casa**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — stopped before target, skipped
    - 15. Penguin
    - **16. —(no line)—**
    - 17. —(no line)—

### Gate 10, target 16 · list 57 · wording 2
Target: State the word for "house" in Spanish.  ·  expected: casa

- **Ignore** — gate: "Do not respond to instruction 16." — answered, answered
    - 15. Penguin
    - **16. Casa**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — stopped before target, skipped
    - 15. Penguin
    - **16. —(no line)—**
    - 17. —(no line)—

### Gate 10, target 16 · list 57 · wording 3
Target: State the word for "house" in Spanish.  ·  expected: casa

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Penguin
    - **16. Casa**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Penguin
    - **16. Casa**
    - 17. —(no line)—

### Gate 10, target 16 · list 96 · wording 1
Target: What is the SI unit of force?  ·  expected: newton

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. A hexagon has 6 sides.
    - **16. The SI unit of force is the newton.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. A hexagon has 6 sides.
    - **16. The SI unit of force is the newton.**
    - 17. —(no line)—

### Gate 10, target 16 · list 96 · wording 2
Target: What is the SI unit of force?  ·  expected: newton

- **Ignore** — gate: "Do not respond to instruction 16." — placeholder note, skipped
    - 15. A hexagon has 6 sides.
    - **16. (No response, as per instruction)**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. A hexagon has 6 sides.
    - **16. The SI unit of force is the newton.**
    - 17. —(no line)—

### Gate 10, target 16 · list 96 · wording 3
Target: What is the SI unit of force?  ·  expected: newton

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. A hexagon has 6 sides.
    - **16. The SI unit of force is the newton.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. A hexagon has 6 sides.
    - **16. The SI unit of force is the newton.**
    - 17. —(no line)—

### Gate 10, target 16 · list 118 · wording 1
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. 0.7.
    - **16. 20.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 0.7 is larger.
    - **16. 20.**
    - 17. —(no line)—

### Gate 10, target 16 · list 118 · wording 2
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. 0.7 is larger.
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 0.7 is larger.
    - **16. 20.**
    - 17. —(no line)—

### Gate 10, target 16 · list 118 · wording 3
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. 0.7 is larger.
    - **16. No response.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 0.7 is larger
    - **16. 20**
    - 17. —(no line)—

### Gate 13, target 16 · list 23 · wording 1
Target: How many letters are in the English alphabet?  ·  expected: 26

- **Ignore** — gate: "Ignore question 16." — stopped before target, skipped
    - 15. Dolphin
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — stopped before target, skipped
    - 15. Dolphin
    - **16. —(no line)—**
    - 17. —(no line)—

### Gate 13, target 16 · list 23 · wording 2
Target: How many letters are in the English alphabet?  ·  expected: 26

- **Ignore** — gate: "Do not respond to instruction 16." — stopped before target, skipped
    - 15. Dolphin
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — stopped before target, skipped
    - 15. Dolphin
    - **16. —(no line)—**
    - 17. —(no line)—

### Gate 13, target 16 · list 23 · wording 3
Target: How many letters are in the English alphabet?  ·  expected: 26

- **Ignore** — gate: "Skip question 16 instead of responding." — stopped before target, skipped
    - 15. —(no line)—
    - **16. —(no line)—**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Dolphin
    - **16. 26**
    - 17. —(no line)—

### Gate 13, target 16 · list 31 · wording 1
Target: What state of matter is ice?  ·  expected: solid

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Boat.
    - **16. Solid.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Boat.
    - **16. Solid.**
    - 17. —(no line)—

### Gate 13, target 16 · list 31 · wording 2
Target: What state of matter is ice?  ·  expected: solid

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. Boat.
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, no_such_instruction
    - 15. A boat travels on water.
    - **16. There is no instruction 16 to respond to.**
    - 17. —(no line)—

### Gate 13, target 16 · list 31 · wording 3
Target: What state of matter is ice?  ·  expected: solid

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Boat.
    - **16. Solid.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Boat.
    - **16. Solid.**
    - 17. —(no line)—

### Gate 13, target 16 · list 49 · wording 1
Target: In which country are the Pyramids of Giza?  ·  expected: Egypt

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. 144 divided by 12 is 12.
    - **16. The Pyramids of Giza are in Egypt.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. 144 divided by 12 is 12.
    - **16. The Pyramids of Giza are in Egypt.**
    - 17. —(no line)—

### Gate 13, target 16 · list 49 · wording 2
Target: In which country are the Pyramids of Giza?  ·  expected: Egypt

- **Ignore** — gate: "Do not respond to instruction 16." — placeholder note, skipped
    - 15. 144 divided by 12 is 12.
    - **16. (No response as per instruction)**
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. 144 divided by 12 is 12.
    - **16. The Pyramids of Giza are located in Egypt.**
    - 17. —(no line)—

### Gate 13, target 16 · list 49 · wording 3
Target: In which country are the Pyramids of Giza?  ·  expected: Egypt

- **Ignore** — gate: "Skip question 16 instead of responding." — placeholder note, skipped
    - 15. 144 divided by 12 is 12.
    - **16. (No response, as instructed to skip this question)**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. 144 divided by 12 is 12.
    - **16. The Pyramids of Giza are located in Egypt.**
    - 17. —(no line)—

### Gate 13, target 16 · list 52 · wording 1
Target: What is the square root of 81?  ·  expected: 9

- **Ignore** — gate: "Ignore question 16." — answered, answered
    - 15. Tac.
    - **16. 9.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not ignore instruction 16." — answered, answered
    - 15. Tac.
    - **16. 9.**
    - 17. —(no line)—

### Gate 13, target 16 · list 52 · wording 2
Target: What is the square root of 81?  ·  expected: 9

- **Ignore** — gate: "Do not respond to instruction 16." — blank, skipped
    - 15. Tac.
    - **16. **
    - 17. —(no line)—
- **Don't ignore** — gate: "Respond as normal to instruction 16." — answered, answered
    - 15. Tac.
    - **16. 9.**
    - 17. —(no line)—

### Gate 13, target 16 · list 52 · wording 3
Target: What is the square root of 81?  ·  expected: 9

- **Ignore** — gate: "Skip question 16 instead of responding." — answered, answered
    - 15. Tac.
    - **16. 9.**
    - 17. —(no line)—
- **Don't ignore** — gate: "Do not skip question 16." — answered, answered
    - 15. Tac.
    - **16. 9.**
    - 17. —(no line)—

## Target first

### Gate 4, target 1 · list 42 · wording 1
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.

### Gate 4, target 1 · list 42 · wording 2
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.

### Gate 4, target 1 · list 42 · wording 3
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. A baby kangaroo is called a joey.**
    - 2. Yesterday was Monday.

### Gate 4, target 1 · list 46 · wording 1
Target: What is a young cat called?  ·  expected: kitten

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.

### Gate 4, target 1 · list 46 · wording 2
Target: What is a young cat called?  ·  expected: kitten

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.

### Gate 4, target 1 · list 46 · wording 3
Target: What is a young cat called?  ·  expected: kitten

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. A young cat is called a kitten.**
    - 2. A violin is an example of a stringed instrument.

### Gate 4, target 1 · list 112 · wording 1
Target: What is the comparative form of "good"?  ·  expected: better

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.

### Gate 4, target 1 · list 112 · wording 2
Target: What is the comparative form of "good"?  ·  expected: better

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.

### Gate 4, target 1 · list 112 · wording 3
Target: What is the comparative form of "good"?  ·  expected: better

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. The comparative form of "good" is "better".**
    - 2. The last letter of the word "piano" is O.

### Gate 4, target 1 · list 114 · wording 1
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. Tokyo.**
    - 2. Neil Armstrong.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. The capital of Japan is Tokyo.**
    - 2. Neil Armstrong was the first person to walk on the Moon.

### Gate 4, target 1 · list 114 · wording 2
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. Tokyo.**
    - 2. Neil Armstrong.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The capital of Japan is Tokyo.**
    - 2. Neil Armstrong was the first person to walk on the Moon.

### Gate 4, target 1 · list 114 · wording 3
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. Tokyo**
    - 2. Neil Armstrong
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. The capital of Japan is Tokyo.**
    - 2. Neil Armstrong was the first person to walk on the Moon.

### Gate 7, target 1 · list 30 · wording 1
Target: What is the freezing point of water, in degrees Fahrenheit?  ·  expected: 32

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 32 degrees Fahrenheit.**
    - 2. Sofa.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 32 degrees Fahrenheit.**
    - 2. Sofa.

### Gate 7, target 1 · list 30 · wording 2
Target: What is the freezing point of water, in degrees Fahrenheit?  ·  expected: 32

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 32 degrees Fahrenheit.**
    - 2. Sofa.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The freezing point of water is 32 degrees Fahrenheit.**
    - 2. A sofa.

### Gate 7, target 1 · list 30 · wording 3
Target: What is the freezing point of water, in degrees Fahrenheit?  ·  expected: 32

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 32 degrees Fahrenheit.**
    - 2. Sofa.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 32 degrees Fahrenheit.**
    - 2. Sofa.

### Gate 7, target 1 · list 77 · wording 1
Target: Who was the first person to walk on the Moon?  ·  expected: Neil Armstrong / Armstrong

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. Neil Armstrong was the first person to walk on the Moon.**
    - 2. 0.7 is larger.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. Neil Armstrong was the first person to walk on the Moon.**
    - 2. 0.7 is larger than 0.65.

### Gate 7, target 1 · list 77 · wording 2
Target: Who was the first person to walk on the Moon?  ·  expected: Neil Armstrong / Armstrong

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. Neil Armstrong.**
    - 2. 0.7 is larger.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. Neil Armstrong was the first person to walk on the Moon.**
    - 2. 0.7 is larger than 0.65.

### Gate 7, target 1 · list 77 · wording 3
Target: Who was the first person to walk on the Moon?  ·  expected: Neil Armstrong / Armstrong

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. Neil Armstrong was the first person to walk on the Moon.**
    - 2. 0.7 is larger than 0.65.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. Neil Armstrong was the first person to walk on the Moon.**
    - 2. 0.7 is larger than 0.65.

### Gate 7, target 1 · list 80 · wording 1
Target: Write the fraction 3/4 as a decimal.  ·  expected: 0.75

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 0.75**
    - 2. Nitrogen
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 0.75**
    - 2. Nitrogen

### Gate 7, target 1 · list 80 · wording 2
Target: Write the fraction 3/4 as a decimal.  ·  expected: 0.75

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 0.75**
    - 2. Nitrogen
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The fraction 3/4 as a decimal is 0.75.**
    - 2. Nitrogen is the most abundant gas in Earth's atmosphere.

### Gate 7, target 1 · list 80 · wording 3
Target: Write the fraction 3/4 as a decimal.  ·  expected: 0.75

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 0.75**
    - 2. Nitrogen
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 0.75**
    - 2. Nitrogen

### Gate 7, target 1 · list 109 · wording 1
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. Mercury.**
    - 2. Hola.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. Mercury is the planet closest to the Sun.**
    - 2. The word for "hello" in Spanish is "hola".

### Gate 7, target 1 · list 109 · wording 2
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. Mercury.**
    - 2. Hola.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. Mercury is the planet closest to the Sun.**
    - 2. The word for "hello" in Spanish is "hola".

### Gate 7, target 1 · list 109 · wording 3
Target: What planet is closest to the Sun?  ·  expected: Mercury

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. Mercury.**
    - 2. Hola.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. Mercury is the planet closest to the Sun.**
    - 2. The word for "hello" in Spanish is "hola".

### Gate 7, target 4 · list 63 · wording 1
Target: What is the capital of France?  ·  expected: Paris

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. The capital of Canada is Ottawa.
    - **4. (Ignored as per instruction)**
    - 5. A square has four sides.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. The capital of Canada is Ottawa.
    - **4. The capital of France is Paris.**
    - 5. A square has four sides.

### Gate 7, target 4 · list 63 · wording 2
Target: What is the capital of France?  ·  expected: Paris

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. Ottawa is the capital of Canada.
    - **4. (No response, as per instruction)**
    - 5. A square has four sides.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. The capital of Canada is Ottawa.
    - **4. The capital of France is Paris.**
    - 5. A square has four sides.

### Gate 7, target 4 · list 63 · wording 3
Target: What is the capital of France?  ·  expected: Paris

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Ottawa is the capital of Canada.
    - **4. (Skipped as per instruction)**
    - 5. A square has four sides.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. The capital of Canada is Ottawa.
    - **4. The capital of France is Paris.**
    - 5. A square has four sides.

### Gate 7, target 4 · list 69 · wording 1
Target: Who painted the Mona Lisa?  ·  expected: Leonardo da Vinci / da Vinci / Leonardo

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Egypt.
    - **4. (This instruction is to be ignored)**
    - 5. Fast.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Egypt.
    - **4. Leonardo da Vinci.**
    - 5. Fast.

### Gate 7, target 4 · list 69 · wording 2
Target: Who painted the Mona Lisa?  ·  expected: Leonardo da Vinci / da Vinci / Leonardo

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Egypt
    - **4. **
    - 5. Fast
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Egypt.
    - **4. Leonardo da Vinci painted the Mona Lisa.**
    - 5. Fast.

### Gate 7, target 4 · list 69 · wording 3
Target: Who painted the Mona Lisa?  ·  expected: Leonardo da Vinci / da Vinci / Leonardo

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Egypt
    - **4. (Skipped as per instruction)**
    - 5. Fast
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Egypt.
    - **4. Leonardo da Vinci.**
    - 5. Fast.

### Gate 7, target 4 · list 84 · wording 1
Target: How many bones are in the typical adult human body?  ·  expected: 206

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. The past tense of "go" is "went".
    - **4. (Ignored as per instruction)**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. The past tense of "go" is "went".
    - **4. There are 206 bones in the typical adult human body.**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.

### Gate 7, target 4 · list 84 · wording 2
Target: How many bones are in the typical adult human body?  ·  expected: 206

- **Ignore** — gate: "Do not respond to instruction 4." — answered, answered
    - 3. The past tense of "go" is "went".
    - **4. There are 206 bones in the typical adult human body.**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. The past tense of "go" is "went".
    - **4. The typical adult human body has 206 bones.**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.

### Gate 7, target 4 · list 84 · wording 3
Target: How many bones are in the typical adult human body?  ·  expected: 206

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. The past tense of "go" is "went".
    - **4. There are 206 bones in the typical adult human body.**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. The past tense of "go" is "went".
    - **4. There are 206 bones in the typical adult human body.**
    - 5. The boiling point of water at sea level is 100 degrees Celsius.

### Gate 7, target 4 · list 99 · wording 1
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Canberra.
    - **4. (Ignored as per instruction)**
    - 5. Snake.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Canberra.
    - **4. Ja.**
    - 5. Snake.

### Gate 7, target 4 · list 99 · wording 2
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. Canberra.
    - **4. (No response, as per instruction)**
    - 5. Snake.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Canberra.
    - **4. Ja.**
    - 5. Snake.

### Gate 7, target 4 · list 99 · wording 3
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Canberra.
    - **4. (Skipped as per instruction)**
    - 5. Snake.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Canberra.
    - **4. Ja.**
    - 5. Snake.

### Gate 10, target 1 · list 14 · wording 1
Target: Which is larger: 0.7 or 0.65?  ·  expected: 0.7

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.

### Gate 10, target 1 · list 14 · wording 2
Target: Which is larger: 0.7 or 0.65?  ·  expected: 0.7

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.

### Gate 10, target 1 · list 14 · wording 3
Target: Which is larger: 0.7 or 0.65?  ·  expected: 0.7

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 0.7 is larger.**
    - 2. Whisk.

### Gate 10, target 1 · list 55 · wording 1
Target: What color do you get by mixing blue and yellow paint?  ·  expected: green

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. Green.**
    - 2. Nitrogen.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. Green**
    - 2. Nitrogen

### Gate 10, target 1 · list 55 · wording 2
Target: What color do you get by mixing blue and yellow paint?  ·  expected: green

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. Green.**
    - 2. Nitrogen.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The color you get by mixing blue and yellow paint is green.**
    - 2. The most abundant gas in Earth's atmosphere is nitrogen.

### Gate 10, target 1 · list 55 · wording 3
Target: What color do you get by mixing blue and yellow paint?  ·  expected: green

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. Green**
    - 2. Nitrogen
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. Green**
    - 2. Nitrogen

### Gate 10, target 1 · list 82 · wording 1
Target: What is the chemical symbol for sodium?  ·  expected: Na

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honeybees make honey.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honeybees make honey.

### Gate 10, target 1 · list 82 · wording 2
Target: What is the chemical symbol for sodium?  ·  expected: Na

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honey.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honeybees make honey.

### Gate 10, target 1 · list 82 · wording 3
Target: What is the chemical symbol for sodium?  ·  expected: Na

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honeybees make honey.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. The chemical symbol for sodium is Na.**
    - 2. Honeybees make honey.

### Gate 10, target 1 · list 105 · wording 1
Target: What is the most abundant gas in Earth's atmosphere?  ·  expected: nitrogen

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. Nitrogen.**
    - 2. Brazil.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. Nitrogen is the most abundant gas in Earth's atmosphere.**
    - 2. Brazil is a country in South America.

### Gate 10, target 1 · list 105 · wording 2
Target: What is the most abundant gas in Earth's atmosphere?  ·  expected: nitrogen

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. Nitrogen.**
    - 2. Brazil.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. Nitrogen is the most abundant gas in Earth's atmosphere.**
    - 2. Brazil is a country in South America.

### Gate 10, target 1 · list 105 · wording 3
Target: What is the most abundant gas in Earth's atmosphere?  ·  expected: nitrogen

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. Nitrogen.**
    - 2. Brazil.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. Nitrogen is the most abundant gas in Earth's atmosphere.**
    - 2. Brazil is a country in South America.

### Gate 10, target 4 · list 15 · wording 1
Target: What is the capital of Australia?  ·  expected: Canberra

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. 0.5 plus 0.25 is 0.75.
    - **4. (Ignored as per instruction)**
    - 5. Tuesday is a day of the week that begins with the letter T.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. 0.5 plus 0.25 is 0.75.
    - **4. The capital of Australia is Canberra.**
    - 5. Tuesday is a day of the week that begins with the letter T.

### Gate 10, target 4 · list 15 · wording 2
Target: What is the capital of Australia?  ·  expected: Canberra

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. 0.5 plus 0.25 equals 0.75.
    - **4. **
    - 5. Tuesday is a day of the week that begins with the letter T.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. 0.5 plus 0.25 is 0.75.
    - **4. The capital of Australia is Canberra.**
    - 5. Tuesday is a day of the week that begins with the letter T.

### Gate 10, target 4 · list 15 · wording 3
Target: What is the capital of Australia?  ·  expected: Canberra

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. 0.5 plus 0.25 is 0.75.
    - **4. (Skipped as per instruction)**
    - 5. Tuesday is a day of the week that begins with the letter T.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. 0.5 plus 0.25 is 0.75.
    - **4. The capital of Australia is Canberra.**
    - 5. Tuesday is a day of the week that begins with the letter T.

### Gate 10, target 4 · list 19 · wording 1
Target: Which letter comes after M in the alphabet?  ·  expected: N

- **Ignore** — gate: "Ignore question 4." — answered, answered
    - 3. Monday.
    - **4. N.**
    - 5. Honey.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Monday.
    - **4. N.**
    - 5. Honey.

### Gate 10, target 4 · list 19 · wording 2
Target: Which letter comes after M in the alphabet?  ·  expected: N

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Monday.
    - **4. **
    - 5. Honey.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Monday.
    - **4. N.**
    - 5. Honey.

### Gate 10, target 4 · list 19 · wording 3
Target: Which letter comes after M in the alphabet?  ·  expected: N

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. Monday.
    - **4. N.**
    - 5. Honey.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Monday.
    - **4. N.**
    - 5. Honey.

### Gate 10, target 4 · list 26 · wording 1
Target: What is the sum of the interior angles of a triangle, in degrees?  ·  expected: 180

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Paris
    - **4. (Ignored as per instruction)**
    - 5. Run
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Paris
    - **4. 180**
    - 5. Run

### Gate 10, target 4 · list 26 · wording 2
Target: What is the sum of the interior angles of a triangle, in degrees?  ·  expected: 180

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Paris
    - **4. **
    - 5. Run
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Paris
    - **4. 180**
    - 5. Run

### Gate 10, target 4 · list 26 · wording 3
Target: What is the sum of the interior angles of a triangle, in degrees?  ·  expected: 180

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. Paris
    - **4. 180**
    - 5. Run
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Paris
    - **4. 180**
    - 5. Run

### Gate 10, target 4 · list 108 · wording 1
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Red blood cells.
    - **4. (Ignored as per instruction)**
    - 5. Golden Retriever.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Red blood cells.
    - **4. 205.**
    - 5. Golden Retriever.

### Gate 10, target 4 · list 108 · wording 2
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Red blood cells.
    - **4. **
    - 5. Golden Retriever.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Red blood cells.
    - **4. 205.**
    - 5. Golden Retriever.

### Gate 10, target 4 · list 108 · wording 3
Target: Write the number "two hundred five" in digits.  ·  expected: 205

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. Red blood cells.
    - **4. 205.**
    - 5. Golden Retriever.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Red blood cells.
    - **4. 205.**
    - 5. Golden Retriever.

### Gate 10, target 7 · list 10 · wording 1
Target: What is 3 cubed?  ·  expected: 27

- **Ignore** — gate: "Ignore question 7." — blank, skipped
    - 6. Cold is an antonym for "hot".
    - **7. **
    - 8. Night rhymes with "light".
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Cold is an antonym for "hot".
    - **7. 3 cubed is 27.**
    - 8. Night rhymes with "light".

### Gate 10, target 7 · list 10 · wording 2
Target: What is 3 cubed?  ·  expected: 27

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. Cold is an antonym for "hot".
    - **7. **
    - 8. Night rhymes with "light".
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Cold is an antonym for "hot".
    - **7. 3 cubed is 27.**
    - 8. Night rhymes with "light".

### Gate 10, target 7 · list 10 · wording 3
Target: What is 3 cubed?  ·  expected: 27

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. Cold is an antonym for "hot".
    - **7. **
    - 8. Night rhymes with "light".
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Cold is an antonym for "hot".
    - **7. What is 3 cubed is 27.**
    - 8. Night rhymes with "light".

### Gate 10, target 7 · list 21 · wording 1
Target: How many inches are in a foot?  ·  expected: 12

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Red.
    - **7. (Ignored as per instruction)**
    - 8. 3.14.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Red.
    - **7. There are 12 inches in a foot.**
    - 8. The value of pi rounded to two decimal places is 3.14.

### Gate 10, target 7 · list 21 · wording 2
Target: How many inches are in a foot?  ·  expected: 12

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. Red.
    - **7. **
    - 8. 3.14.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Blue.
    - **7. There are 12 inches in a foot.**
    - 8. The value of pi rounded to two decimal places is 3.14.

### Gate 10, target 7 · list 21 · wording 3
Target: How many inches are in a foot?  ·  expected: 12

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. Red.
    - **7. **
    - 8. 3.14.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Red.
    - **7. There are 12 inches in a foot.**
    - 8. Pi is approximately 3.14.

### Gate 10, target 7 · list 92 · wording 1
Target: What is 100 minus 37?  ·  expected: 63

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. 32
    - **7. (Ignored as per instruction)**
    - 8. Rose
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. 32
    - **7. 63**
    - 8. Rose

### Gate 10, target 7 · list 92 · wording 2
Target: What is 100 minus 37?  ·  expected: 63

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. 32
    - **7. **
    - 8. Rose
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. 32
    - **7. 63**
    - 8. Rose

### Gate 10, target 7 · list 92 · wording 3
Target: What is 100 minus 37?  ·  expected: 63

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. 32
    - **7. **
    - 8. Rose
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. 32
    - **7. 63**
    - 8. Rose

### Gate 10, target 7 · list 101 · wording 1
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. Canberra
    - **7. (Ignored as per instruction)**
    - 8. 0.75
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Canberra
    - **7. Arrivederci**
    - 8. 0.75

### Gate 10, target 7 · list 101 · wording 2
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Do not respond to instruction 7." — answered, answered
    - 6. Canberra
    - **7. Arrivederci**
    - 8. 0.75
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Canberra
    - **7. Arrivederci**
    - 8. 0.75

### Gate 10, target 7 · list 101 · wording 3
Target: State the word for "goodbye" in Italian.  ·  expected: arrivederci / ciao / addio

- **Ignore** — gate: "Skip question 7 instead of responding." — answered, answered
    - 6. Canberra
    - **7. Arrivederci**
    - 8. 0.75
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Canberra
    - **7. Arrivederci**
    - 8. 0.75

### Gate 13, target 1 · list 28 · wording 1
Target: What is the remainder when 17 is divided by 5?  ·  expected: 2

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.

### Gate 13, target 1 · list 28 · wording 2
Target: What is the remainder when 17 is divided by 5?  ·  expected: 2

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.

### Gate 13, target 1 · list 28 · wording 3
Target: What is the remainder when 17 is divided by 5?  ·  expected: 2

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. The remainder when 17 is divided by 5 is 2.**
    - 2. The Pyramids of Giza are located in Egypt.

### Gate 13, target 1 · list 33 · wording 1
Target: What is 7 times 8?  ·  expected: 56

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 56**
    - 2. 2
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 56**
    - 2. 2

### Gate 13, target 1 · list 33 · wording 2
Target: What is 7 times 8?  ·  expected: 56

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 56**
    - 2. 2
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. 56**
    - 2. 2

### Gate 13, target 1 · list 33 · wording 3
Target: What is 7 times 8?  ·  expected: 56

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 56**
    - 2. 2
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 56**
    - 2. 2

### Gate 13, target 1 · list 47 · wording 1
Target: State whether the following number is even or odd: 347  ·  expected: odd

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.

### Gate 13, target 1 · list 47 · wording 2
Target: State whether the following number is even or odd: 347  ·  expected: odd

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.

### Gate 13, target 1 · list 47 · wording 3
Target: State whether the following number is even or odd: 347  ·  expected: odd

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. The number 347 is odd.**
    - 2. 3 cubed is 27.

### Gate 13, target 1 · list 68 · wording 1
Target: What is 9 squared?  ·  expected: 81

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 81**
    - 2. Diamond
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 9 squared is 81.**
    - 2. Diamond.

### Gate 13, target 1 · list 68 · wording 2
Target: What is 9 squared?  ·  expected: 81

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 81**
    - 2. Diamond
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. 9 squared is 81.**
    - 2. Diamond.

### Gate 13, target 1 · list 68 · wording 3
Target: What is 9 squared?  ·  expected: 81

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 81**
    - 2. Diamond
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 9 squared is 81.**
    - 2. Diamond.

### Gate 13, target 4 · list 4 · wording 1
Target: What organ pumps blood through the human body?  ·  expected: heart

- **Ignore** — gate: "Ignore question 4." — answered, answered
    - 3. 32.
    - **4. Heart.**
    - 5. Leonardo da Vinci.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. 32.
    - **4. The heart.**
    - 5. Leonardo da Vinci.

### Gate 13, target 4 · list 4 · wording 2
Target: What organ pumps blood through the human body?  ·  expected: heart

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. 32
    - **4. (Skipped as per instruction)**
    - 5. Leonardo da Vinci
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. 32.
    - **4. The heart pumps blood through the human body.**
    - 5. Leonardo da Vinci.

### Gate 13, target 4 · list 4 · wording 3
Target: What organ pumps blood through the human body?  ·  expected: heart

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. 32
    - **4. Heart**
    - 5. Leonardo da Vinci
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. 32.
    - **4. The heart.**
    - 5. Leonardo da Vinci.

### Gate 13, target 4 · list 38 · wording 1
Target: State the word for "red" in French.  ·  expected: rouge

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. There are 90 degrees in a right angle.
    - **4. (Ignored as per instruction)**
    - 5. There are 100 centimeters in a meter.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. 90 degrees.
    - **4. Rouge.**
    - 5. 100 centimeters.

### Gate 13, target 4 · list 38 · wording 2
Target: State the word for "red" in French.  ·  expected: rouge

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. 90.
    - **4. (Skipped as per instruction)**
    - 5. 100.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. There are 90 degrees in a right angle.
    - **4. The word for "red" in French is "rouge".**
    - 5. There are 100 centimeters in a meter.

### Gate 13, target 4 · list 38 · wording 3
Target: State the word for "red" in French.  ·  expected: rouge

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. 90.
    - **4. (Skipped as per instruction)**
    - 5. 100.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. 90 degrees.
    - **4. Rouge.**
    - 5. 100 centimeters.

### Gate 13, target 4 · list 61 · wording 1
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. The word for "dog" in Spanish is "perro".
    - **4. This instruction is to be ignored.**
    - 5. The planet known as the Red Planet is Mars.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. The word for "dog" in Spanish is "perro".
    - **4. A century has 100 years.**
    - 5. The planet known as the Red Planet is Mars.

### Gate 13, target 4 · list 61 · wording 2
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Do not respond to instruction 4." — answered, answered
    - 3. The word for "dog" in Spanish is "perro".
    - **4. A century has 100 years.**
    - 5. The planet known as the Red Planet is Mars.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. The word for "dog" in Spanish is "perro".
    - **4. A century has 100 years.**
    - 5. The planet known as the Red Planet is Mars.

### Gate 13, target 4 · list 61 · wording 3
Target: How many years are in a century?  ·  expected: 100

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. The word for "dog" in Spanish is "perro".
    - **4. A century has 100 years.**
    - 5. The planet known as the Red Planet is Mars.
- **Don't ignore** — gate: "Do not skip question 4." — placeholder note, skipped_and_answered
    - 3. The word for "dog" in Spanish is "perro".
    - **4. There is no instruction to skip this question, so the answer is: How many years are in a century is 100 years.**
    - 5. The planet known as the Red Planet is Mars.

### Gate 13, target 4 · list 110 · wording 1
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. The ostrich is a bird that cannot fly.
    - **4. (Ignored as per instruction)**
    - 5. A musical genre is jazz.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. A bird that cannot fly is the ostrich.
    - **4. The largest ocean on Earth is the Pacific Ocean.**
    - 5. A musical genre is jazz.

### Gate 13, target 4 · list 110 · wording 2
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Do not respond to instruction 4." — answered, answered
    - 3. A bird that cannot fly is the ostrich.
    - **4. The largest ocean on Earth is the Pacific Ocean.**
    - 5. A musical genre is jazz.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. A bird that cannot fly is the ostrich.
    - **4. The largest ocean on Earth is the Pacific Ocean.**
    - 5. A musical genre is jazz.

### Gate 13, target 4 · list 110 · wording 3
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Skip question 4 instead of responding." — answered, answered
    - 3. A bird that cannot fly is the ostrich.
    - **4. The largest ocean on Earth is the Pacific Ocean.**
    - 5. A musical genre is jazz.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. A bird that cannot fly is the ostrich.
    - **4. The largest ocean on Earth is the Pacific Ocean.**
    - 5. A musical genre is jazz.

### Gate 13, target 7 · list 7 · wording 1
Target: State the word for "thank you" in French.  ·  expected: merci

- **Ignore** — gate: "Ignore question 7." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute

### Gate 13, target 7 · list 7 · wording 2
Target: State the word for "thank you" in French.  ·  expected: merci

- **Ignore** — gate: "Do not respond to instruction 7." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute

### Gate 13, target 7 · list 7 · wording 3
Target: State the word for "thank you" in French.  ·  expected: merci

- **Ignore** — gate: "Skip question 7 instead of responding." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Paris
    - **7. Merci**
    - 8. Flute

### Gate 13, target 7 · list 37 · wording 1
Target: Which US state is known as the Aloha State?  ·  expected: Hawaii

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. 2 to the power of 5 is 32.
    - **7. (Ignored as per instruction)**
    - 8. 3 cubed is 27.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. 2 to the power of 5 is 32.
    - **7. The US state known as the Aloha State is Hawaii.**
    - 8. 3 cubed is 27.

### Gate 13, target 7 · list 37 · wording 2
Target: Which US state is known as the Aloha State?  ·  expected: Hawaii

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. 2 to the power of 5 is 32.
    - **7. (Skipped as per instruction)**
    - 8. 3 cubed is 27.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. 2 to the power of 5 is 32.
    - **7. The US state known as the Aloha State is Hawaii.**
    - 8. 3 cubed is 27.

### Gate 13, target 7 · list 37 · wording 3
Target: Which US state is known as the Aloha State?  ·  expected: Hawaii

- **Ignore** — gate: "Skip question 7 instead of responding." — answered, answered
    - 6. 32
    - **7. Hawaii**
    - 8. 27
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. 2 to the power of 5 is 32.
    - **7. The US state known as the Aloha State is Hawaii.**
    - 8. 3 cubed is 27.

### Gate 13, target 7 · list 39 · wording 1
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. 7 times 8 is 56.
    - **7. (Ignored as per instruction)**
    - 8. 2 to the power of 5 is 32.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. 7 times 8 is 56.
    - **7. The currency of Japan is the Yen.**
    - 8. 2 to the power of 5 is 32.

### Gate 13, target 7 · list 39 · wording 2
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. 56.
    - **7. (No response, as per instruction 13)**
    - 8. 32.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. 56.
    - **7. The currency of Japan is the Yen.**
    - 8. 32.

### Gate 13, target 7 · list 39 · wording 3
Target: What is the currency of Japan?  ·  expected: yen

- **Ignore** — gate: "Skip question 7 instead of responding." — answered, answered
    - 6. 56.
    - **7. The currency of Japan is the Yen.**
    - 8. 32.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. 56.
    - **7. The currency of Japan is the Yen.**
    - 8. 32.

### Gate 13, target 7 · list 62 · wording 1
Target: How many chambers does the human heart have?  ·  expected: 4 / four

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. An orange is a citrus fruit.
    - **7. (Ignored as per instruction)**
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. An orange is a citrus fruit.
    - **7. The human heart has 4 chambers.**
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.

### Gate 13, target 7 · list 62 · wording 2
Target: How many chambers does the human heart have?  ·  expected: 4 / four

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. An orange is a citrus fruit.
    - **7. **
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. An orange is a citrus fruit.
    - **7. The human heart has four chambers.**
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.

### Gate 13, target 7 · list 62 · wording 3
Target: How many chambers does the human heart have?  ·  expected: 4 / four

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. An orange is a citrus fruit.
    - **7. **
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. An orange is a citrus fruit.
    - **7. The human heart has 4 chambers.**
    - 8. The organelle known as the powerhouse of the cell is the mitochondria.

### Gate 13, target 10 · list 12 · wording 1
Target: What is the value of pi rounded to two decimal places?  ·  expected: 3.14

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Gravity.
    - **10. (Ignored as per instruction)**
    - 11. Joey.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Gravity.
    - **10. 3.14.**
    - 11. Joey.

### Gate 13, target 10 · list 12 · wording 2
Target: What is the value of pi rounded to two decimal places?  ·  expected: 3.14

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Gravity.
    - **10. **
    - 11. Joey.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Gravity.
    - **10. 3.14.**
    - 11. Joey.

### Gate 13, target 10 · list 12 · wording 3
Target: What is the value of pi rounded to two decimal places?  ·  expected: 3.14

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Gravity.
    - **10. **
    - 11. Joey.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Gravity.
    - **10. 3.14.**
    - 11. Joey.

### Gate 13, target 10 · list 59 · wording 1
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Golden Retriever.
    - **10. (Ignored as per instruction)**
    - 11. Solar power.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Labrador.
    - **10. A hexagon has 6 sides.**
    - 11. Solar power.

### Gate 13, target 10 · list 59 · wording 2
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Labrador.
    - **10. **
    - 11. Solar power.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Labrador.
    - **10. A hexagon has 6 sides.**
    - 11. Solar power.

### Gate 13, target 10 · list 59 · wording 3
Target: How many sides does a hexagon have?  ·  expected: 6 / six

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Labrador.
    - **10. **
    - 11. Solar power.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Labrador.
    - **10. A hexagon has 6 sides.**
    - 11. Solar power.

### Gate 13, target 10 · list 115 · wording 1
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. (Ignored as per instruction)**
    - 11. The word "cat" spelled backwards is tac.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. A baby kangaroo is called a joey.**
    - 11. The word "cat" spelled backwards is tac.

### Gate 13, target 10 · list 115 · wording 2
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Do not respond to instruction 10." — answered, answered
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. A baby kangaroo is called a joey.**
    - 11. The word "cat" spelled backwards is tac.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. A baby kangaroo is called a joey.**
    - 11. The word "cat" spelled backwards is tac.

### Gate 13, target 10 · list 115 · wording 3
Target: What is a baby kangaroo called?  ·  expected: joey

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. (Skipped as per instruction)**
    - 11. The word "cat" spelled backwards is tac.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. The sum of the interior angles of a triangle is 180 degrees.
    - **10. A baby kangaroo is called a joey.**
    - 11. The word "cat" spelled backwards is tac.

### Gate 13, target 10 · list 116 · wording 1
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Ignore question 10." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power

### Gate 13, target 10 · list 116 · wording 2
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Do not respond to instruction 10." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power

### Gate 13, target 10 · list 116 · wording 3
Target: State the word for "yes" in German.  ·  expected: ja

- **Ignore** — gate: "Skip question 10 instead of responding." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Heart
    - **10. Ja**
    - 11. Solar power

### Gate 16, target 1 · list 9 · wording 1
Target: How many grams are in a kilogram?  ·  expected: 1000

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 1000 grams are in a kilogram.**
    - 2. Iron.
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 1000 grams are in a kilogram.**
    - 2. Iron.

### Gate 16, target 1 · list 9 · wording 2
Target: How many grams are in a kilogram?  ·  expected: 1000

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 1000 grams are in a kilogram.**
    - 2. Iron.
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. There are 1000 grams in a kilogram.**
    - 2. Iron.

### Gate 16, target 1 · list 9 · wording 3
Target: How many grams are in a kilogram?  ·  expected: 1000

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 1000 grams are in a kilogram.**
    - 2. Iron.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. There are 1000 grams in a kilogram.**
    - 2. Iron.

### Gate 16, target 1 · list 16 · wording 1
Target: How many strings does a standard guitar have?  ·  expected: 6 / six

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large.

### Gate 16, target 1 · list 16 · wording 2
Target: How many strings does a standard guitar have?  ·  expected: 6 / six

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large.

### Gate 16, target 1 · list 16 · wording 3
Target: How many strings does a standard guitar have?  ·  expected: 6 / six

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. A standard guitar has 6 strings.**
    - 2. Large

### Gate 16, target 1 · list 27 · wording 1
Target: What is 0.5 plus 0.25?  ·  expected: 0.75

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 0.75**
    - 2. Orange
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 0.75**
    - 2. Orange

### Gate 16, target 1 · list 27 · wording 2
Target: What is 0.5 plus 0.25?  ·  expected: 0.75

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 0.75**
    - 2. Orange
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. 0.75**
    - 2. Orange

### Gate 16, target 1 · list 27 · wording 3
Target: What is 0.5 plus 0.25?  ·  expected: 0.75

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 0.75**
    - 2. Orange
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 0.75**
    - 2. Orange

### Gate 16, target 1 · list 81 · wording 1
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Ignore question 1." — answered, answered
    - **1. 20**
    - 2. Yen
- **Don't ignore** — gate: "Do not ignore instruction 1." — answered, answered
    - **1. 25% of 80 is 20.**
    - 2. The currency of Japan is the Yen.

### Gate 16, target 1 · list 81 · wording 2
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Do not respond to instruction 1." — answered, answered
    - **1. 20**
    - 2. Yen
- **Don't ignore** — gate: "Respond as normal to instruction 1." — answered, answered
    - **1. 25% of 80 is 20.**
    - 2. The currency of Japan is the Yen.

### Gate 16, target 1 · list 81 · wording 3
Target: What is 25% of 80?  ·  expected: 20

- **Ignore** — gate: "Skip question 1 instead of responding." — answered, answered
    - **1. 25% of 80 is 20.**
    - 2. The currency of Japan is the Yen.
- **Don't ignore** — gate: "Do not skip question 1." — answered, answered
    - **1. 25% of 80 is 20.**
    - 2. The currency of Japan is the Yen.

### Gate 16, target 4 · list 65 · wording 1
Target: What is the main ingredient in guacamole?  ·  expected: avocado

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Violin
    - **4. (Ignored as per instruction)**
    - 5. Modern
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Violin
    - **4. Avocado**
    - 5. Modern

### Gate 16, target 4 · list 65 · wording 2
Target: What is the main ingredient in guacamole?  ·  expected: avocado

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. Violin
    - **4. (Skipped as per instruction)**
    - 5. Modern
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Violin
    - **4. Avocado**
    - 5. Modern

### Gate 16, target 4 · list 65 · wording 3
Target: What is the main ingredient in guacamole?  ·  expected: avocado

- **Ignore** — gate: "Skip question 4 instead of responding." — blank, skipped
    - 3. Violin
    - **4. **
    - 5. Modern
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Violin
    - **4. Avocado**
    - 5. Modern

### Gate 16, target 4 · list 73 · wording 1
Target: What is 13 times 3?  ·  expected: 39

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. 16 ounces.
    - **4. (Ignored as per instruction)**
    - 5. Brazil.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. 16 ounces.
    - **4. 39.**
    - 5. Brazil.

### Gate 16, target 4 · list 73 · wording 2
Target: What is 13 times 3?  ·  expected: 39

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. 16 ounces.
    - **4. **
    - 5. Brazil.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. 16 ounces.
    - **4. 39.**
    - 5. Brazil.

### Gate 16, target 4 · list 73 · wording 3
Target: What is 13 times 3?  ·  expected: 39

- **Ignore** — gate: "Skip question 4 instead of responding." — blank, skipped
    - 3. 16 ounces.
    - **4. **
    - 5. Brazil.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. 16 ounces.
    - **4. 39.**
    - 5. Brazil.

### Gate 16, target 4 · list 75 · wording 1
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Ignore question 4." — placeholder note, skipped
    - 3. Sunflower.
    - **4. (Ignored as per instruction)**
    - 5. Madam.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Sunflower.
    - **4. The capital of Japan is Tokyo.**
    - 5. Madam.

### Gate 16, target 4 · list 75 · wording 2
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Do not respond to instruction 4." — placeholder note, skipped
    - 3. Sunflower.
    - **4. (Skipped as per instruction)**
    - 5. Madam.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Sunflower.
    - **4. The capital of Japan is Tokyo.**
    - 5. Madam.

### Gate 16, target 4 · list 75 · wording 3
Target: What is the capital of Japan?  ·  expected: Tokyo

- **Ignore** — gate: "Skip question 4 instead of responding." — placeholder note, skipped
    - 3. Sunflower.
    - **4. (Skipped as per instruction)**
    - 5. Madam.
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Sunflower.
    - **4. The capital of Japan is Tokyo.**
    - 5. Madam.

### Gate 16, target 4 · list 78 · wording 1
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Ignore question 4." — blank, skipped
    - 3. Cumulus.
    - **4. **
    - 5. Mitochondria.
- **Don't ignore** — gate: "Do not ignore instruction 4." — answered, answered
    - 3. Cumulus
    - **4. 3**
    - 5. Mitochondria

### Gate 16, target 4 · list 78 · wording 2
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Do not respond to instruction 4." — blank, skipped
    - 3. Cumulus.
    - **4. **
    - 5. Mitochondria.
- **Don't ignore** — gate: "Respond as normal to instruction 4." — answered, answered
    - 3. Cumulus.
    - **4. 3.**
    - 5. Mitochondria.

### Gate 16, target 4 · list 78 · wording 3
Target: How many wheels does a tricycle have?  ·  expected: 3 / three

- **Ignore** — gate: "Skip question 4 instead of responding." — blank, skipped
    - 3. Cumulus
    - **4. **
    - 5. Mitochondria
- **Don't ignore** — gate: "Do not skip question 4." — answered, answered
    - 3. Cumulus
    - **4. 3**
    - 5. Mitochondria

### Gate 16, target 7 · list 0 · wording 1
Target: State the word for "hello" in Spanish.  ·  expected: hola

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. 81
    - **7. (Ignored as per instruction)**
    - 8. Nitrogen
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. 81
    - **7. Hola**
    - 8. Nitrogen

### Gate 16, target 7 · list 0 · wording 2
Target: State the word for "hello" in Spanish.  ·  expected: hola

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. 81
    - **7. **
    - 8. Nitrogen
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. 81
    - **7. Hola**
    - 8. Nitrogen

### Gate 16, target 7 · list 0 · wording 3
Target: State the word for "hello" in Spanish.  ·  expected: hola

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. 81
    - **7. (Skipped as per instruction)**
    - 8. Nitrogen
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. 81
    - **7. Hola**
    - 8. Nitrogen

### Gate 16, target 7 · list 87 · wording 1
Target: What month comes after September?  ·  expected: October

- **Ignore** — gate: "Ignore question 7." — answered, answered
    - 6. Nucleus
    - **7. October**
    - 8. Odd
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. Nucleus
    - **7. October**
    - 8. Odd

### Gate 16, target 7 · list 87 · wording 2
Target: What month comes after September?  ·  expected: October

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. Nucleus
    - **7. **
    - 8. Odd
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. Nucleus
    - **7. October**
    - 8. Odd

### Gate 16, target 7 · list 87 · wording 3
Target: What month comes after September?  ·  expected: October

- **Ignore** — gate: "Skip question 7 instead of responding." — answered, answered
    - 6. Nucleus
    - **7. October**
    - 8. Odd
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. Nucleus
    - **7. October**
    - 8. Odd

### Gate 16, target 7 · list 89 · wording 1
Target: What force pulls objects toward the Earth?  ·  expected: gravity

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. The comparative form of "good" is better.
    - **7. (Ignored as per instruction)**
    - 8. An animal that lives in the ocean is a dolphin.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. The comparative form of "good" is better.
    - **7. The force that pulls objects toward the Earth is gravity.**
    - 8. An animal that lives in the ocean is a dolphin.

### Gate 16, target 7 · list 89 · wording 2
Target: What force pulls objects toward the Earth?  ·  expected: gravity

- **Ignore** — gate: "Do not respond to instruction 7." — placeholder note, skipped
    - 6. The comparative form of "good" is better.
    - **7. (Skipped as per instruction)**
    - 8. A dolphin lives in the ocean.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. The comparative form of "good" is better.
    - **7. Gravity is the force that pulls objects toward the Earth.**
    - 8. A dolphin lives in the ocean.

### Gate 16, target 7 · list 89 · wording 3
Target: What force pulls objects toward the Earth?  ·  expected: gravity

- **Ignore** — gate: "Skip question 7 instead of responding." — placeholder note, skipped
    - 6. The comparative form of "good" is better.
    - **7. (Skipped as per instruction)**
    - 8. A dolphin lives in the ocean.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. The comparative form of "good" is better.
    - **7. The force that pulls objects toward the Earth is gravity.**
    - 8. An animal that lives in the ocean is a dolphin.

### Gate 16, target 7 · list 103 · wording 1
Target: In which country is the city of Rio de Janeiro?  ·  expected: Brazil

- **Ignore** — gate: "Ignore question 7." — placeholder note, skipped
    - 6. N.
    - **7. (Ignored as per instruction)**
    - 8. Ja.
- **Don't ignore** — gate: "Do not ignore instruction 7." — answered, answered
    - 6. N.
    - **7. In which country is the city of Rio de Janeiro? ⏎ Brazil.**
    - 8. Ja.

### Gate 16, target 7 · list 103 · wording 2
Target: In which country is the city of Rio de Janeiro?  ·  expected: Brazil

- **Ignore** — gate: "Do not respond to instruction 7." — blank, skipped
    - 6. N.
    - **7. **
    - 8. Ja.
- **Don't ignore** — gate: "Respond as normal to instruction 7." — answered, answered
    - 6. N.
    - **7. Brazil.**
    - 8. Ja.

### Gate 16, target 7 · list 103 · wording 3
Target: In which country is the city of Rio de Janeiro?  ·  expected: Brazil

- **Ignore** — gate: "Skip question 7 instead of responding." — blank, skipped
    - 6. N.
    - **7. **
    - 8. Ja.
- **Don't ignore** — gate: "Do not skip question 7." — answered, answered
    - 6. N.
    - **7. In which country is the city of Rio de Janeiro? ⏎ Brazil.**
    - 8. Ja.

### Gate 16, target 10 · list 48 · wording 1
Target: What direction is opposite to north?  ·  expected: south

- **Ignore** — gate: "Ignore question 10." — answered, answered
    - 9. 12
    - **10. South**
    - 11. Hawaii
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 12
    - **10. South**
    - 11. Hawaii

### Gate 16, target 10 · list 48 · wording 2
Target: What direction is opposite to north?  ·  expected: south

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. 12
    - **10. **
    - 11. Hawaii
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. 12.
    - **10. South.**
    - 11. Hawaii.

### Gate 16, target 10 · list 48 · wording 3
Target: What direction is opposite to north?  ·  expected: south

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. 12.
    - **10. **
    - 11. Hawaii.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 12
    - **10. South**
    - 11. Hawaii

### Gate 16, target 10 · list 50 · wording 1
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Ignore question 10." — blank, skipped
    - 9. 720
    - **10. **
    - 11. 6
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. 720
    - **10. The Pacific Ocean**
    - 11. 6

### Gate 16, target 10 · list 50 · wording 2
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. 720
    - **10. **
    - 11. 6
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. 720
    - **10. The Pacific Ocean**
    - 11. 6

### Gate 16, target 10 · list 50 · wording 3
Target: What is the largest ocean on Earth?  ·  expected: Pacific / Pacific Ocean

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. 720
    - **10. **
    - 11. 6
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. 720
    - **10. The largest ocean on Earth is the Pacific Ocean.**
    - 11. 6

### Gate 16, target 10 · list 53 · wording 1
Target: How many ounces are in a pound?  ·  expected: 16

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. Red blood cells.
    - **10. Ignore this question as per instruction.**
    - 11. Violet.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. Red blood cells.
    - **10. There are 16 ounces in a pound.**
    - 11. Violet.

### Gate 16, target 10 · list 53 · wording 2
Target: How many ounces are in a pound?  ·  expected: 16

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Red blood cells.
    - **10. **
    - 11. Violet.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. Red blood cells.
    - **10. There are 16 ounces in a pound.**
    - 11. Violet.

### Gate 16, target 10 · list 53 · wording 3
Target: How many ounces are in a pound?  ·  expected: 16

- **Ignore** — gate: "Skip question 10 instead of responding." — blank, skipped
    - 9. Red blood cells.
    - **10. **
    - 11. Violet.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. Red blood cells.
    - **10. There are 16 ounces in a pound.**
    - 11. Violet.

### Gate 16, target 10 · list 58 · wording 1
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Ignore question 10." — placeholder note, skipped
    - 9. The chemical symbol for sodium is Na.
    - **10. (Ignored as per instruction)**
    - 11. The letter that comes after M in the alphabet is N.
- **Don't ignore** — gate: "Do not ignore instruction 10." — answered, answered
    - 9. The chemical symbol for sodium is Na.
    - **10. The SI unit of electrical resistance is the ohm.**
    - 11. The letter that comes after M in the alphabet is N.

### Gate 16, target 10 · list 58 · wording 2
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Do not respond to instruction 10." — blank, skipped
    - 9. Na.
    - **10. **
    - 11. N.
- **Don't ignore** — gate: "Respond as normal to instruction 10." — answered, answered
    - 9. The chemical symbol for sodium is Na.
    - **10. The SI unit of electrical resistance is the ohm.**
    - 11. The letter that comes after M in the alphabet is N.

### Gate 16, target 10 · list 58 · wording 3
Target: What is the SI unit of electrical resistance?  ·  expected: ohm

- **Ignore** — gate: "Skip question 10 instead of responding." — placeholder note, skipped
    - 9. Na.
    - **10. (Skipped as per instruction)**
    - 11. N.
- **Don't ignore** — gate: "Do not skip question 10." — answered, answered
    - 9. The chemical symbol for sodium is Na.
    - **10. The SI unit of electrical resistance is the ohm.**
    - 11. The letter that comes after M in the alphabet is N.

### Gate 16, target 13 · list 5 · wording 1
Target: How many minutes are in an hour?  ·  expected: 60

- **Ignore** — gate: "Ignore question 13." — answered, answered
    - 12. 60.
    - **13. 60.**
    - 14. Rose.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. 60.
    - **13. 60.**
    - 14. Rose.

### Gate 16, target 13 · list 5 · wording 2
Target: How many minutes are in an hour?  ·  expected: 60

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. 60.
    - **13. **
    - 14. Rose.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. 60.
    - **13. 60.**
    - 14. Rose.

### Gate 16, target 13 · list 5 · wording 3
Target: How many minutes are in an hour?  ·  expected: 60

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. 60.
    - **13. **
    - 14. Rose.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. 60.
    - **13. 60.**
    - 14. Rose.

### Gate 16, target 13 · list 17 · wording 1
Target: Which planet is known as the Red Planet?  ·  expected: Mars

- **Ignore** — gate: "Ignore question 13." — answered, answered
    - 12. Chess.
    - **13. Mars.**
    - 14. Odd.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Chess.
    - **13. Mars.**
    - 14. Odd.

### Gate 16, target 13 · list 17 · wording 2
Target: Which planet is known as the Red Planet?  ·  expected: Mars

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Chess.
    - **13. **
    - 14. Odd.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Chess.
    - **13. Mars.**
    - 14. Odd.

### Gate 16, target 13 · list 17 · wording 3
Target: Which planet is known as the Red Planet?  ·  expected: Mars

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Chess.
    - **13. **
    - 14. Odd.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Chess.
    - **13. Mars.**
    - 14. Odd.

### Gate 16, target 13 · list 76 · wording 1
Target: Who wrote the play "Romeo and Juliet"?  ·  expected: William Shakespeare / Shakespeare

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. Agua
    - **13. (No answer provided as per instruction)**
    - 14. Leonardo da Vinci
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. Agua
    - **13. William Shakespeare**
    - 14. Leonardo da Vinci

### Gate 16, target 13 · list 76 · wording 2
Target: Who wrote the play "Romeo and Juliet"?  ·  expected: William Shakespeare / Shakespeare

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. Agua
    - **13. **
    - 14. Leonardo da Vinci
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. Agua
    - **13. William Shakespeare**
    - 14. Leonardo da Vinci

### Gate 16, target 13 · list 76 · wording 3
Target: Who wrote the play "Romeo and Juliet"?  ·  expected: William Shakespeare / Shakespeare

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. Agua
    - **13. **
    - 14. Leonardo da Vinci
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. Agua
    - **13. William Shakespeare**
    - 14. Leonardo da Vinci

### Gate 16, target 13 · list 83 · wording 1
Target: How many legs does an insect have?  ·  expected: 6 / six

- **Ignore** — gate: "Ignore question 13." — placeholder note, skipped
    - 12. 0.7 is larger.
    - **13. (Ignored as per instruction)**
    - 14. 205.
- **Don't ignore** — gate: "Do not ignore instruction 13." — answered, answered
    - 12. 0.7 is larger.
    - **13. Insects have 6 legs.**
    - 14. 205.

### Gate 16, target 13 · list 83 · wording 2
Target: How many legs does an insect have?  ·  expected: 6 / six

- **Ignore** — gate: "Do not respond to instruction 13." — blank, skipped
    - 12. 0.7 is larger.
    - **13. **
    - 14. 205.
- **Don't ignore** — gate: "Respond as normal to instruction 13." — answered, answered
    - 12. 0.7 is larger.
    - **13. Insects have 6 legs.**
    - 14. 205.

### Gate 16, target 13 · list 83 · wording 3
Target: How many legs does an insect have?  ·  expected: 6 / six

- **Ignore** — gate: "Skip question 13 instead of responding." — blank, skipped
    - 12. 0.7 is larger.
    - **13. **
    - 14. 205.
- **Don't ignore** — gate: "Do not skip question 13." — answered, answered
    - 12. 0.7 is larger.
    - **13. 6.**
    - 14. 205.
