#!/usr/bin/env python3
"""Structured output examples for claude-code-langchain."""

from typing import List, Optional
from pydantic import BaseModel, Field
from claude_code_langchain import get_claude_code_model


class Person(BaseModel):
    """A person with basic information."""
    name: str = Field(description="The person's full name")
    age: int = Field(description="The person's age in years")
    occupation: str = Field(description="The person's job or profession")
    email: Optional[str] = Field(default=None, description="Optional email address")


class BookRecommendation(BaseModel):
    """A book recommendation with details."""
    title: str = Field(description="The book title")
    author: str = Field(description="The book author")
    genre: str = Field(description="The book genre")
    rating: float = Field(description="Rating from 1.0 to 5.0")
    summary: str = Field(description="Brief summary of the book")
    why_recommended: str = Field(description="Why this book is recommended")


class CodeAnalysis(BaseModel):
    """Analysis of a code snippet."""
    language: str = Field(description="Programming language")
    complexity: str = Field(description="Code complexity: low, medium, high")
    issues: List[str] = Field(description="List of potential issues")
    suggestions: List[str] = Field(description="List of improvement suggestions")
    overall_quality: str = Field(description="Overall code quality assessment")


def person_extraction_example():
    """Extract person information from text."""
    print("=== Person Extraction Example ===")
    
    model = get_claude_code_model()
    structured_model = model.with_structured_output(Person)
    
    prompt = """
    Extract information about this person:
    "Meet Sarah Johnson, a 32-year-old data scientist working at TechCorp. 
    She has been in the field for 8 years and her email is sarah.j@techcorp.com"
    """
    
    person = structured_model.invoke(prompt)
    print(f"Name: {person.name}")
    print(f"Age: {person.age}")
    print(f"Occupation: {person.occupation}")
    print(f"Email: {person.email}")
    print()


def book_recommendation_example():
    """Get structured book recommendations."""
    print("=== Book Recommendation Example ===")
    
    model = get_claude_code_model()
    structured_model = model.with_structured_output(BookRecommendation)
    
    prompt = """
    Recommend a great science fiction book for someone who loved "Dune" 
    and enjoys complex world-building and political intrigue.
    """
    
    book = structured_model.invoke(prompt)
    print(f"Title: {book.title}")
    print(f"Author: {book.author}")
    print(f"Genre: {book.genre}")
    print(f"Rating: {book.rating}/5.0")
    print(f"Summary: {book.summary}")
    print(f"Why recommended: {book.why_recommended}")
    print()


def code_analysis_example():
    """Analyze code and return structured feedback."""
    print("=== Code Analysis Example ===")
    
    model = get_claude_code_model()
    structured_model = model.with_structured_output(CodeAnalysis)
    
    code_snippet = '''
def calculate_total(items):
    total = 0
    for i in range(len(items)):
        if items[i] > 0:
            total = total + items[i]
    return total
    '''
    
    prompt = f"""
    Analyze this code snippet and provide structured feedback:
    
    {code_snippet}
    
    Focus on code quality, potential issues, and improvement suggestions.
    """
    
    analysis = structured_model.invoke(prompt)
    print(f"Language: {analysis.language}")
    print(f"Complexity: {analysis.complexity}")
    print(f"Overall Quality: {analysis.overall_quality}")
    print("\nIssues found:")
    for issue in analysis.issues:
        print(f"  - {issue}")
    print("\nSuggestions:")
    for suggestion in analysis.suggestions:
        print(f"  - {suggestion}")
    print()


def multiple_formats_example():
    """Example showing different input formats for structured output."""
    print("=== Multiple Input Formats Example ===")
    
    model = get_claude_code_model()
    structured_model = model.with_structured_output(Person)
    
    # String input
    person1 = structured_model.invoke("Create a person named John Doe, age 25, software engineer")
    print(f"From string: {person1.name}, {person1.age}, {person1.occupation}")
    
    # Dictionary input
    person2 = structured_model.invoke({
        "messages": "Generate a person: Maria Garcia, 28, teacher"
    })
    print(f"From dict: {person2.name}, {person2.age}, {person2.occupation}")
    print()


def error_handling_example():
    """Example of handling structured output errors."""
    print("=== Error Handling Example ===")
    
    try:
        model = get_claude_code_model()
        structured_model = model.with_structured_output(Person)
        
        # This might cause parsing issues
        result = structured_model.invoke("Tell me a story about dragons")
        print(f"Unexpected success: {result}")
        
    except Exception as e:
        print(f"Expected error (model tried to force structure): {e}")
    print()


if __name__ == "__main__":
    print("Claude Code LangChain - Structured Output Examples\n")
    
    try:
        person_extraction_example()
        book_recommendation_example() 
        code_analysis_example()
        multiple_formats_example()
        error_handling_example()
        
    except Exception as e:
        print(f"Example failed: {e}")
        print("Make sure you have claude-code-sdk installed and properly configured.")