# Logic coverage in software testing

## Predicates and clauses

A predicate is an expression that evaluates to true or false, such as the condition of an if statement. A clause is a predicate that contains no logical operators. For example, in the predicate (a > 5 && b) || c there are three clauses: a > 5, b and c.

Logic coverage criteria decide which combinations of clause values the tests must cover. They are used for code, for specifications written as conditions, and for finite state machine guards.

## Predicate coverage

Predicate coverage requires that each predicate is made true by at least one test and false by at least one test. It is the same as branch coverage when the predicates come from if statements. It is weak because it can be satisfied without ever changing some of the clauses.

## Clause coverage

Clause coverage requires that each clause is made true and false at least once. Clause coverage does not imply predicate coverage. It is possible to flip every clause and still have the whole predicate take only one value.

Combinatorial coverage, also called multiple condition coverage, tests every possible combination of clause values. For n clauses this needs 2 to the power n tests, which quickly becomes too many.

## Active clause coverage

A clause determines the predicate when changing only that clause changes the value of the whole predicate. Active clause coverage (ACC) picks each clause in turn as the major clause, sets the other minor clauses so that the major clause determines the predicate, and then tests the major clause both true and false.

There are three versions. General active clause coverage lets the minor clauses take different values in the two tests, and the predicate need not change. Restricted active clause coverage (RACC) requires the minor clauses to keep the same values in both tests. Correlated active clause coverage (CACC) allows the minor clauses to differ but requires the predicate value to be different in the two tests.

## MC/DC

Modified condition/decision coverage (MC/DC) is the name used in avionics standards such as DO-178C. It is the same idea as active clause coverage: every condition must be shown to independently affect the outcome of the decision. CACC is usually taken as the meaning of MC/DC.

## Inactive clause coverage

Inactive clause coverage checks the opposite case. The minor clauses are set so that the major clause does not determine the predicate, and the major clause is still tested both true and false. This makes sure that changing a clause that should not matter really does not change the result.
